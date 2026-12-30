"""Prepare single-speaker German and English clips for DSM training."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import sphn
import torch
from safetensors.torch import save_file
from scipy.signal import resample_poly

from dsm import DEVICE, TimingOverflow, load_model, pack

URL = ("https://huggingface.co/datasets/Thorsten-Voice/TV-24kHz-2025.12-Neutral-FT-Mini/"
       "resolve/afacb9d80927c36307dc16991c99b927ffa0a702/data/train-00000-of-00001.parquet")
SHA256 = "14f6d382896f67e99b703f3377af327088b9ed2a412db8a81db322950f30dd0f"


def thorsten():
    import pyarrow.parquet as pq

    source = Path(".cache/thorsten-mini.parquet")
    source.parent.mkdir(exist_ok=True)
    if not source.exists():
        with urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected Thorsten Mini download")
        source.write_bytes(data)
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Corrupt dataset cache: {source}")
    folder = Path("data/thorsten-mini")
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for i, record in enumerate(pq.read_table(source).to_pylist(), 1):
        path = f"{i:02}.wav"
        (folder / path).write_bytes(record["audio"]["bytes"])
        rows.append({"path": path, "text": record["text"], "split": "val" if i % 10 == 0 else "train"})
    manifest = folder / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return manifest


class Aligner:
    """Whisper attention/DTW with the *given* transcript, never a new transcription."""
    def __init__(self, name):
        import whisper
        from whisper.tokenizer import get_tokenizer
        self.model = whisper.load_model(name, device=DEVICE, download_root=".cache/whisper")
        self.tokenizers = {lang: get_tokenizer(True, language=lang, task="transcribe")
                           for lang in ("de", "en")}

    def __call__(self, wav, words, lang):
        import whisper
        from whisper.timing import find_alignment
        x = resample_poly(wav, 2, 3)  # 24 kHz -> 16 kHz
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(x), n_mels=self.model.dims.n_mels)
        text = " " + " ".join(words)
        tokenizer = self.tokenizers[lang]
        timings = find_alignment(self.model, tokenizer, tokenizer.encode(text),
                                 mel.to(DEVICE), len(x) // 160)
        # Whisper can split off punctuation. Keep only whitespace boundaries.
        if "".join(t.word for t in timings) != text:
            raise ValueError("Whisper alignment does not match the transcript")
        starts = [float(t.start) for t in timings if t.word.startswith(" ")]
        if len(starts) != len(words):
            raise ValueError("Whisper word boundaries do not match DSM entries")
        return starts


def frame_audio(wav, seconds, tts):
    """Keep the waveform and word boundaries on the same 80 ms clock."""
    hop = round(tts.mimi.sample_rate / tts.mimi.frame_rate)
    lead = tts.machine.initial_padding
    tail = tts.final_padding - max(tts.lm.delays)
    frames = np.pad(wav, (0, -len(wav) % hop)).reshape(-1, hop)
    # Measure AC power only: a microphone's constant DC offset is not speech.
    # Do not let zero padding create an artificial edge in the final frame.
    power = frames.var(axis=1)
    if rest := len(wav) % hop:
        power[-1] = wav[-rest:].var()
    active = np.flatnonzero(power > max(np.percentile(power, 90) * .01, 10 ** (-55 / 10)))
    if not len(active):
        raise ValueError("No speech detected")

    # Whisper DTW starts the first word at zero even if Record was pressed early.
    # Keep two frames of context before speech and never trim past the next word.
    onsets = [round(s * tts.mimi.frame_rate) for s in seconds]
    trim = max(0, int(active[0]) - 2)
    if len(onsets) > 1:
        trim = min(trim, max(0, onsets[1] - 1))
    starts = [lead + max(0, t - trim) for t in onsets]
    end = max(lead + int(active[-1]) + 1 - trim, starts[-1] + 1)
    if end > lead + len(frames) - trim:
        raise ValueError("Last word starts beyond recording")
    padded = np.pad(frames[trim:].ravel(), (lead * hop, tail * hop))[:(end + tail) * hop]
    return padded, starts, end, trim


@torch.no_grad()
def prepare(args):
    manifest = args.manifest or thorsten()
    tts = load_model(args.model)
    mimi = tts.mimi
    aligner = None
    args.output.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        path = manifest.parent / row["path"]
        lang = row.get("lang", "de")
        if lang not in ("de", "en"):
            raise ValueError(f"Unknown language {lang} for {path}")
        if row.get("split", "train") not in ("train", "val"):
            raise ValueError(f"Unknown split: {row['split']}")
        audio, _ = sphn.read(str(path), sample_rate=mimi.sample_rate)
        wav = audio.mean(axis=0)
        if not 0.3 <= len(wav) / mimi.sample_rate <= 30 or not np.isfinite(wav).all():
            raise ValueError(f"Expected a finite 0.3–30 second recording: {path}")
        entries = tts.prepare_script([row["text"]])
        words = [e.text for e in entries]
        if not words or not all(words):
            raise ValueError(f"Expected plain text for {path}")
        if "starts" not in row:
            if aligner is None:
                aligner = Aligner(args.whisper)
            row["starts"] = aligner(wav, words, lang)
        seconds = row["starts"]
        if (len(seconds) != len(words) or seconds != sorted(seconds)
                or not all(0 <= s < len(wav) / mimi.sample_rate for s in seconds)):
            raise ValueError(f"Expected ordered start times in seconds for {len(words)} words: {path}")
        try:
            padded, starts, end, trim = frame_audio(wav, seconds, tts)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        item = dict(row, path=str(path.resolve()), trim_frames=trim, end_frame=end)
        tokens = mimi.encode(torch.from_numpy(padded)[None, None].to(DEVICE))[0]
        try:
            codes, actions, actual = pack(tts, entries, starts, end, tokens)
        except TimingOverflow as error:
            skipped.append(dict(item, reason=str(error)))
            continue
        shifts = [a - b for a, b in zip(actual, starts + [end])]
        worst = max(range(len(shifts)), key=lambda i: abs(shifts[i]))
        drift = abs(shifts[worst])
        item.update(frames=actual, max_drift=drift)
        if drift > args.max_drift:
            boundary = f"word {worst+1} ({words[worst]})" if worst < len(words) else "end"
            item["reason"] = f"{boundary} shifted by {shifts[worst]*80:+d} ms"
            skipped.append(item)
            continue
        item["file"] = f"{len(rows):06}.safetensors"
        save_file({"codes": codes, "actions": actions}, args.output / item["file"])
        rows.append(item)
    for name, items in [("index", rows), ("rejected", skipped)]:
        (args.output / f"{name}.json").write_text(json.dumps(items, indent=2, ensure_ascii=False))
    nval = sum(r.get("split") == "val" for r in rows)
    for r in skipped:
        print(f"Excluded {Path(r['path']).name}: {r['reason']}")
    print(f"{len(rows)-nval} train, {nval} validation, {len(skipped)} excluded for timing drift")
    if len(rows) == nval:
        raise ValueError("No training examples left")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Local base folder (default: download from Kyutai)")
    parser.add_argument("--manifest", type=Path, help="Defaults to downloading Thorsten Mini")
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    parser.add_argument("--whisper", default="small")
    parser.add_argument("--max-drift", type=int, default=5, help="Maximum onset shift in 80 ms frames")
    prepare(parser.parse_args())
