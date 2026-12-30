"""Regression test: streaming generation versus teacher forcing, without a WAV round trip."""
import argparse
from pathlib import Path

import torch

from dsm import initial_voice, load_model, schedule
from moshi.utils.compile import no_cuda_graph


@torch.no_grad()
def replay(tts, voice, text, fp32):
    lm = tts.lm
    entries = tts.prepare_script([text])
    attrs = [tts.make_condition_attributes([voice])]
    text_logits, audio_logits = [], []
    hooks = [lm.text_linear.register_forward_hook(lambda m, x, y: text_logits.append(y.clone()))]
    hooks += [layer.register_forward_hook(lambda m, x, y: audio_logits.append(y.clone()))
              for layer in lm.linears]
    try:
        with no_cuda_graph():
            result = tts.generate([entries], attrs, use_sampling=False)
    finally:
        for hook in hooks:
            hook.remove()

    codes = torch.cat(result.frames, -1)
    length = codes.shape[-1]
    mux, _, times = schedule(tts.machine, entries, result.all_consumption_times[0],
                             result.end_steps[0], length)
    assert times == result.all_consumption_times[0] + result.end_steps
    assert torch.equal(mux, codes[0, 0].cpu())
    assert (codes[:, 1:, :tts.delay_steps] == -1).all()
    provider = lm.condition_provider
    out = lm(codes, provider(provider.prepare(attrs)))
    assert not out.mask[:, :, :tts.delay_steps].any()

    def compare(name, a, b):
        delta = (a.float() - b.float()).abs()
        errors = (a.argmax(-1) != b.argmax(-1)).sum().item()
        print(f"{name}: {errors}/{a.numel() // a.shape[-1]} different argmax, "
              f"max |Δ|={delta.max().item():.6g}")
        assert delta.isfinite().all()
        if fp32:
            torch.testing.assert_close(a, b, atol=2e-4, rtol=1e-5)
            assert errors == 0

    compare("text", torch.cat(text_logits, 1)[:, :length], out.text_logits[:, 0])
    # Streaming emits logits in delayed order; LM.forward returns them undelayed.
    streamed = torch.stack(audio_logits).reshape(-1, tts.n_q, lm.card)
    aligned = torch.stack([streamed[d:d + length, q] for q, d in enumerate(lm.delays[1:])])
    mask = out.mask[0]
    compare("audio", aligned[mask], out.logits[0][mask])
    assert torch.equal(aligned[mask].argmax(-1), codes[0, 1:][mask])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--voice", type=Path)
    parser.add_argument("--text", default="The raspberry marmalade he made was delicious.")
    parser.add_argument("--bf16", action="store_true", help="Report numerical drift without FP32 thresholds")
    args = parser.parse_args()
    replay(load_model(args.model, fp32=not args.bf16), args.voice or initial_voice(), args.text, not args.bf16)
