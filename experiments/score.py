"""Use Whisper as an intelligibility proxy for short listening tests."""
import argparse
import json
import re
from pathlib import Path

import whisper


def words(text):
    return re.findall(r"\w+", text.lower())


def distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (a != b)))
        previous = current
    return previous[-1]


def score(model, folder):
    rows = []
    errors = count = 0
    for name, lang, text in json.loads((folder / "prompts.json").read_text()):
        result = model.transcribe(str(folder / f"{name}.wav"), language=lang,
                                  temperature=0, condition_on_previous_text=False)
        hypothesis = result["text"].strip()
        edits = distance(words(text), words(hypothesis))
        if name.startswith(("val-", "test-")):
            errors += edits
            count += len(words(text))
        rows.append(dict(name=name, reference=text, hypothesis=hypothesis, word_errors=edits))
        print(f"{name}: {hypothesis}")
    if count:
        print(f"{folder} WER: {errors}/{count} = {errors/count:.1%}")
    (folder / "transcripts.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--whisper", default="small")
    args = parser.parse_args()
    model = whisper.load_model(args.whisper, download_root=".cache/whisper")
    for folder in args.folders:
        score(model, folder)
