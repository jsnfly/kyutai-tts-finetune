"""Render short tests or extended stories for paired listening and ASR scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from dsm import initial_voice, load_model


@torch.no_grad()
def decode_result(tts, result):
    """Keep the individual stop time of each sentence in a batch."""
    if None in result.end_steps:
        raise RuntimeError("Generation hit the length limit")
    frames = torch.cat(result.frames, -1)
    for i, end in enumerate(result.end_steps):
        # LMGen has already undone the acoustic delay.
        n = end + tts.final_padding - max(tts.lm.delays)
        codes = frames[i:i + 1, 1:, tts.delay_steps:tts.delay_steps + n]
        if codes.shape[-1] != n or (codes < 0).any():
            raise RuntimeError("Invalid generated audio frames")
        audio = tts.mimi.decode(codes)[0, 0].cpu().numpy()
        if not np.isfinite(audio).all():
            raise RuntimeError("Nonfinite audio")
        peak = np.abs(audio).max()
        if peak > 1:
            audio = audio * (0.98 / peak)
        yield (audio * 32767).round().astype(np.int16)


def prompts(data, stories):
    if stories:
        texts = json.loads(Path(__file__).with_name("longform.json").read_text())
        return [(name + "-1", lang, texts[name][0] + " " + texts[name + "_continuation"][0])
                for name, lang in (("german", "de"), ("english", "en"))]
    if data:
        rows = json.loads((data / "index.json").read_text())
        return [(f"val-{i:03}", r.get("lang", "de"), r["text"])
                for i, r in enumerate(rows) if r.get("split") == "val"]
    lines = Path(__file__).with_name("german-test.txt").read_text().splitlines()
    return [(f"test-{i:03}", "de", text) for i, text in enumerate(lines, 1) if text.strip()]


@torch.no_grad()
def run(args):
    samples = prompts(args.data, args.stories)
    if not samples:
        raise ValueError("No validation clips")
    tts = load_model(args.model)
    voice = args.voice
    if voice is None and args.model:
        local = args.model / ("voice.wav" + tts.voice_suffix)
        if local.exists():
            voice = local
    attrs = tts.make_condition_attributes([voice or initial_voice()])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "prompts.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False))
    torch.manual_seed(args.seed)
    records = []
    for start in range(0, len(samples), 8):
        group = samples[start:start + 8]
        scripts = [tts.prepare_script([text]) for _, _, text in group]
        result = tts.generate(scripts, [attrs] * len(group))
        for i, pcm in enumerate(decode_result(tts, result)):
            name, lang, text = group[i]
            rate = tts.mimi.sample_rate
            wavfile.write(args.output / f"{name}.wav", rate, pcm)
            print(f"{name}: {len(pcm)/rate:.2f}s", flush=True)
            records.append(dict(name=name, lang=lang, text=text, seconds=len(pcm) / rate,
                                starts=[t / tts.mimi.frame_rate for _, t in result.all_transcripts[i]]))
    (args.output / "generation.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Local base or export folder")
    parser.add_argument("--voice", type=Path, help="Override the starting or exported voice")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True, help="New listening directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--data", type=Path, help="Use held-out clips from this prepared folder")
    group.add_argument("--stories", action="store_true", help="Use the two extended stories")
    run(parser.parse_args())
