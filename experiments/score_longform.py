"""Check long-form outputs with Whisper, reference-word alignment and silence measurements."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
import whisper

from .score import words


def align(ref, hyp):
    """Return insertions, deletions and substitutions indexed by reference word."""
    costs = [list(range(len(hyp) + 1))]
    for i, a in enumerate(ref, 1):
        row = [i]
        for j, b in enumerate(hyp, 1):
            row.append(min(row[-1] + 1, costs[-1][j] + 1, costs[-1][j-1] + (a != b)))
        costs.append(row)
    i, j = len(ref), len(hyp)
    errors = []
    while i or j:
        if i and j and ref[i-1] == hyp[j-1]:
            i -= 1
            j -= 1
        elif i and costs[i][j] == costs[i-1][j] + 1:
            i -= 1
            errors.append((i, "del", ref[i], ""))
        elif j and costs[i][j] == costs[i][j-1] + 1:
            j -= 1
            errors.append((min(i, len(ref)-1), "ins", "", hyp[j]))
        else:
            i -= 1
            j -= 1
            errors.append((i, "sub", ref[i], hyp[j]))
    return errors[::-1]


def acoustic_stats(path):
    rate, pcm = wavfile.read(path)
    x = pcm.astype(float) / 32768
    hop = rate // 100
    levels = x[:len(x)//hop*hop].reshape(-1, hop).var(axis=1)
    quiet = levels < 10 ** (-45 / 10)
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    pauses = [(a/100, (b-a)/100) for a, b in edges.reshape(-1, 2) if a and b < len(quiet)]
    return dict(longest_pause=max((s for _, s in pauses), default=0),
                pauses_1s=[(s, d) for s, d in pauses if d >= 1.],
                rms_db=[round(10 * np.log10(chunk.mean() + 1e-12), 1)
                        for chunk in np.array_split(levels, 3)])


def summarize(folder):
    rows = json.loads((folder / "scores.json").read_text())
    print(folder)
    for name in dict.fromkeys(r["name"].rsplit("-", 1)[0] for r in rows):
        samples = [r for r in rows if r["name"].startswith(name + "-")]
        timings = [t for r in samples for t in r["starts"]]
        mistakes = [(r["starts"][i], op) for r in samples for i, op, _, _ in r["errors"]]
        seconds = [r["seconds"] for r in samples]
        print(f"{name}: {min(seconds):.1f}–{max(seconds):.1f}s, "
              f"{len(mistakes)}/{len(timings)} WER {len(mistakes)/len(timings):.1%}, "
              f"{dict(Counter(op for _, op in mistakes))}, "
              f"max internal quiet {max(r['longest_pause'] for r in samples):.2f}s")
        if min(seconds) > 80:
            for start, end in [(0, 40), (40, 80), (80, 120), (120, float("inf"))]:
                count = sum(start <= t < end for t in timings)
                n = sum(start <= t < end for t, _ in mistakes)
                if count:
                    label = f"{start}–{end}s" if np.isfinite(end) else f"{start}s onward"
                    print(f"  {label}: {n}/{count} ({n/count:.1%})")


def evaluate(model, folder):
    rows = json.loads((folder / "generation.json").read_text())
    for row in rows:
        path = folder / (row["name"] + ".wav")
        result = model.transcribe(str(path), language=row["lang"], temperature=0,
                                  condition_on_previous_text=False)
        row.update(acoustic_stats(path))
        row["transcript"] = result["text"].strip()
        ref = words(row["text"])
        assert len(ref) == len(row["starts"])
        errors = align(ref, words(row["transcript"]))
        row["errors"] = errors
        row["word_count"] = len(ref)
        print(f"{row['name']}: {len(errors)}/{len(ref)} errors, longest pause {row['longest_pause']}s",
              flush=True)
    (folder / "scores.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--summary-only", action="store_true", help="Reuse scores.json")
    args = parser.parse_args()
    if not args.summary_only:
        model = whisper.load_model("small", download_root=".cache/whisper")
    for folder in args.folders:
        if not args.summary_only:
            evaluate(model, folder)
        summarize(folder)
