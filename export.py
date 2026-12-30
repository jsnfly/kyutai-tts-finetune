"""Merge a training checkpoint into an ordinary, standalone Moshi TTS model."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors.torch import load_file, save_file

from adapters import SCALE
from dsm import BASE, REVISION, VOICE, VOICE_REVISION, base_folder


# Moshi 0.2.11 renames the original projection tensors when loading them.
# Restore the on-disk keys so Moshi itself can load the exported checkpoint.
PROJECTIONS = {
    "self_attn.in_projs.0": "self_attn.in_proj_weight",
    "self_attn.out_projs.0": "self_attn.out_proj.weight",
    "gating.linear_in": "gating.linear_in.weight",
    "gating.linear_out": "gating.linear_out.weight",
}
BASE_SHA256 = "726ddadd90a080c89cbc6b217745296ef32d8e25666d30f81a09e8ae5c9e0f0c"


@torch.no_grad()
def merge(weights, adapter, layers):
    """Replace only the trained matrices. Keep all other weights and dtypes."""
    voice = adapter["speaker_wavs"]
    if voice.shape != (1, 512, 125) or not voice.is_floating_point() or not voice.isfinite().all():
        raise ValueError("Invalid speaker_wavs for DSM TTS 1.6B")
    if len(adapter) == 1:  # speaker-only run
        return voice
    names = {}
    for i in range(layers):
        prefix = f"transformer.layers.{i}."
        for src, dst in PROJECTIONS.items():
            names[prefix + src] = prefix + dst
    expected = {f"{name}.lora_{side}.weight" for name in names for side in "AB"}
    if set(adapter) != expected | {"speaker_wavs"}:
        raise ValueError("Missing or unexpected adapter tensors")
    for name, dst in names.items():
        a = adapter[name + ".lora_A.weight"]
        b = adapter[name + ".lora_B.weight"]
        w = weights[dst]
        if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1] or not a.shape[0]
                or w.shape != (b.shape[0], a.shape[1])):
            raise ValueError(f"Incompatible projection: {name}")
        # Accumulate in FP32, round only once to the original weight precision.
        merged = torch.addmm(w.float(), b.float(), a.float(), alpha=SCALE).to(w.dtype)
        if not merged.isfinite().all():
            raise ValueError(f"Nonfinite projection: {name}")
        weights[dst] = merged
    return voice


def voice_credit(checkpoint):
    """Identify known initializations without exporting any local paths."""
    config = checkpoint.parent / "config.json"
    if config.exists():
        initial = json.loads(config.read_text()).get("voice", "unknown")
        if initial is None or str(initial).endswith(VOICE):
            return (f"Starting voice: [Unmute donation 0a67](https://huggingface.co/"
                    f"kyutai/tts-voices/blob/{VOICE_REVISION}/{VOICE}), CC0.")
        if str(initial).endswith("ears/p033/freeform_speech_01.wav.1e68beda@240.safetensors"):
            return ("Starting voice: Kyutai's [EARS p033](https://huggingface.co/kyutai/"
                    "tts-voices#ears), derived from [EARS](https://sp-uhh.github.io/ears_dataset/), "
                    "[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). "
                    "Check permissions before any commercial use.")
    return "Starting voice unverified. Check the original training run and its voice license."


def export(checkpoint, output, model=None):
    if output.exists():
        raise FileExistsError(f"Choose a new export directory: {output}")
    model = model or base_folder()
    config = json.loads((model / "config.json").read_text())
    base = model / config["moshi_name"]
    with base.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != BASE_SHA256:
            raise ValueError("Expected the original Kyutai TTS 1.6B weights, before adaptation")
    weights = load_file(base)
    voice = merge(weights, load_file(checkpoint), config["num_layers"])
    info = config["model_id"]
    voice_name = f"voice.wav.{info['sig']}@{info['epoch']}.safetensors"
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        save_file(weights, folder / "model.safetensors")
        save_file({"speaker_wavs": voice}, folder / voice_name,
                  metadata={"sig": info["sig"], "epoch": str(info["epoch"])})
        config["moshi_name"] = "model.safetensors"
        for key in ("mimi_name", "tokenizer_name"):
            src = model / config[key]
            config[key] = src.name
            shutil.copyfile(src, folder / src.name)
        (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        request = {"id": "sample", "turns": ["Guten Morgen! Wie geht es dir?"], "voices": ["voice.wav"]}
        (folder / "example.jsonl").write_text(json.dumps(request) + "\n")
        (folder / "README.md").write_text(
            f"# Adapted Kyutai TTS 1.6B\n\nBase: [Kyutai](https://huggingface.co/{BASE}/tree/{REVISION}), "
            "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
            "Changes: optimized the speaker tensor and merged any temporal LoRA updates. "
            "Mimi and SentencePiece are unchanged.\n\n" + voice_credit(checkpoint) +
            "\n\nReview recording permissions and attribution before sharing. "
            "This directory contains a personal voice.\n\n"
            "Run here with Moshi 0.2.11:\n\n```sh\n"
            "python -m moshi.run_tts --config config.json --moshi-weight model.safetensors "
            f"--mimi-weight {config['mimi_name']} --tokenizer {config['tokenizer_name']} "
            "--only-wav example.jsonl\n```\n", encoding="utf-8")
        folder.rename(output)
    print(f"Model: {output / 'model.safetensors'}\nVoice: {output / voice_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New, private directory")
    parser.add_argument("--model", type=Path, help="Local base folder (default: download from Kyutai)")
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.model)
