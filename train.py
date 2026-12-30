"""Train a single voice and optional DSM backbone LoRA adapters."""
import argparse
import json
import random
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn.functional import pad

from dsm import IGNORE, initial_voice, load_model
from adapters import install, losses, save
from moshi.conditioners import TensorCondition


def batch(items, device):
    length = max(x["codes"].shape[-1] for x in items)

    def stack(key, value):
        return torch.stack([pad(x[key], (0, length - x[key].shape[-1]), value=value)
                            for x in items]).to(device)

    return stack("codes", -1), stack("actions", IGNORE)


def train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows = json.loads((args.data / "index.json").read_text())
    train_rows = [r for r in rows if r.get("split", "train") == "train"][:args.limit]
    val_rows = [r for r in rows if r.get("split") == "val"]
    if (not train_rows or args.steps < 1 or args.batch < 1 or args.eval_every < 1
            or args.rank < 0 or (args.limit is not None and args.limit < 1)):
        raise ValueError("Check dataset, steps, batch, evaluation interval and rank")
    voice_path = args.voice or initial_voice()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    tts = load_model(args.model, fp32=args.fp32)
    lm = tts.lm
    params = install(lm, args.rank)
    lm.transformer.checkpointing = lm.depformer.checkpointing = args.checkpointing
    provider = lm.condition_provider
    attrs = tts.make_condition_attributes([voice_path])
    template = provider.prepare([attrs])["speaker_wavs"]
    speaker = torch.nn.Parameter(load_file(voice_path)["speaker_wavs"].float().to(lm.device))
    optimizer = torch.optim.AdamW([
        {"params": list(params.values()), "lr": args.lr},
        {"params": [speaker], "lr": args.voice_lr, "weight_decay": 0.0},
    ])
    n = sum(p.numel() for p in params.values())
    print(f"{len(train_rows)} train, {len(val_rows)} validation, {n:,} LoRA + {speaker.numel():,} speaker parameters")

    def forward(records):
        size = len(records)
        codes, actions = batch([load_file(args.data / r["file"]) for r in records], lm.device)
        prepared = provider.prepare([attrs] * size)
        # Only the first of the five speaker slots is active and trainable.
        voice = pad(speaker.transpose(1, 2), (0, 0, 0, template.tensor.size(1) - speaker.size(2)))
        prepared["speaker_wavs"] = TensorCondition(voice.expand(size, -1, -1), template.mask.expand(size, -1))
        conditions = provider(prepared)
        with torch.autocast(lm.device.type, dtype=torch.bfloat16, enabled=lm.dtype == torch.bfloat16):
            out = lm(codes, conditions)
        return losses(out, codes, actions)

    weights = torch.tensor([1., 1., args.action_weight], device=lm.device)
    history = args.output / "loss.jsonl"

    def report(step, split, values):
        total = (values @ weights).item()
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite {split} losses at step {step}")
        row = dict(step=step, split=split, total=total,
                   **dict(zip(("semantic", "acoustic", "action"), values.tolist())))
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        with history.open("a") as f:
            print(json.dumps(row), file=f)
        return total

    @torch.no_grad()
    def evaluate(step):
        lm.eval()
        scores = torch.stack([forward([r]) for r in val_rows]).mean(0)
        lm.train()
        return report(step, "val", scores)

    best = evaluate(0) if val_rows else float("inf")
    pending = []
    running = []
    for step in range(1, args.steps + 1):
        if not pending:
            pending = train_rows.copy()
            rng.shuffle(pending)
        items = pending[:args.batch]
        del pending[:args.batch]
        optimizer.zero_grad(set_to_none=True)
        values = forward(items)
        (values @ weights).backward()
        if step == 1:
            if speaker.grad is None or not speaker.grad.any():
                raise RuntimeError("Missing speaker gradient")
            if params and not any(p.grad is not None and p.grad.any() for p in params.values()):
                raise RuntimeError("Missing adapter gradients")
        torch.nn.utils.clip_grad_norm_([*params.values(), speaker], 1., error_if_nonfinite=True)
        optimizer.step()
        running.append(values.detach())
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            report(step, "train", torch.stack(running).mean(0))
            running.clear()
        if step % args.eval_every == 0 or step == args.steps:
            save(args.output / "last.safetensors", params, speaker, step)
            if val_rows:
                score = evaluate(step)
                if score < best:
                    best = score
                    save(args.output / "best.safetensors", params, speaker, step)
    if lm.device.type == "cuda":
        print(f"Peak allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--model", type=Path, help="Local base folder (default: download from Kyutai)")
    parser.add_argument("--voice", type=Path, help="Starting voice file (default: Kyutai CC0 donation 0a67)")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--limit", type=int, help="Train on the first N training examples only")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--rank", type=int, default=16, help="Set to 0 for speaker-only")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--voice-lr", type=float, default=0.01)
    parser.add_argument("--action-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--checkpointing", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    train(parser.parse_args())
