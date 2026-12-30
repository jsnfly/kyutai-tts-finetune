"""LoRA on the temporal backbone only. Speaker tensors use the stock voice format."""
import torch
from safetensors.torch import save_file

from dsm import IGNORE
from moshi.modules.lora import replace_all_linear_with_lora


SCALE = 2.0


def install(lm, rank):
    lm.requires_grad_(False)
    if rank:
        # Train FP32 master parameters under autocast.
        for layer in lm.transformer.layers:
            for block in (layer.self_attn, layer.gating):
                replace_all_linear_with_lora(block, rank, scaling=SCALE, dtype=torch.float32)
    params = {name: p for name, p in lm.named_parameters() if p.requires_grad}
    for name, p in params.items():
        if ".lora_B." in name:
            torch.nn.init.zeros_(p)
    lm.train()
    return params


def save(path, params, speaker, step):
    weights = {k: v.detach().contiguous() for k, v in params.items()}
    weights["speaker_wavs"] = speaker.detach().contiguous()
    save_file(weights, path, metadata={"step": str(step)})


def losses(out, codes, actions):
    """Indices must be selected BEFORE CE: undelay fills invalid logits with NaN."""
    ce = torch.nn.functional.cross_entropy
    valid = out.mask & (codes[:, 1:] >= 0)
    text_valid = out.text_mask[:, 0] & (actions != IGNORE)
    semantic = ce(out.logits[:, 0][valid[:, 0]].float(), codes[:, 1][valid[:, 0]])
    acoustic = ce(out.logits[:, 1:][valid[:, 1:]].float(), codes[:, 2:][valid[:, 1:]])
    action = ce(out.text_logits[:, 0][text_valid].float(), actions[text_valid])
    return torch.stack([semantic, acoustic, action])
