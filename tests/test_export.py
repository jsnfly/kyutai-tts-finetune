"""CPU checks for the stock Moshi weight layout and LoRA scaling."""
import pytest
import torch
from moshi.modules.lora import LoRALinear

from export import merge, voice_credit


def test_merge_matches_moshi():
    voice = torch.zeros(1, 512, 125)
    adapter = {"speaker_wavs": voice}
    weights = {"other": torch.ones(3)}
    expected = weights.copy()
    prefix = "transformer.layers.0."
    for src, dst in [
        ("self_attn.in_projs.0", "self_attn.in_proj_weight"),
        ("self_attn.out_projs.0", "self_attn.out_proj.weight"),
        ("gating.linear_in", "gating.linear_in.weight"),
        ("gating.linear_out", "gating.linear_out.weight"),
    ]:
        layer = LoRALinear(5, 3, rank=2, scaling=2., dtype=torch.float32)
        weights[prefix + dst] = layer.frozen_W.weight
        expected[prefix + dst] = layer.merge_weight()
        adapter[prefix + src + ".lora_A.weight"] = layer.lora_A.weight
        adapter[prefix + src + ".lora_B.weight"] = layer.lora_B.weight
    assert merge(weights, adapter, 1) is voice
    torch.testing.assert_close(weights, expected)


def test_speaker_only_and_malformed_checkpoints():
    voice = torch.zeros(1, 512, 125)
    assert merge({}, {"speaker_wavs": voice}, 1) is voice
    with pytest.raises(ValueError, match="adapter tensors"):
        merge({}, {"speaker_wavs": voice, "unknown": voice}, 1)
    with pytest.raises(ValueError, match="speaker_wavs"):
        merge({}, {"speaker_wavs": voice.fill_(torch.nan)}, 1)


def test_voice_origin(tmp_path):
    checkpoint = tmp_path / "best.safetensors"
    config = tmp_path / "config.json"
    assert "unverified" in voice_credit(checkpoint)
    config.write_text('{"voice": null}')
    assert "CC0" in voice_credit(checkpoint)
    config.write_text('{"voice": "private/ears/p033/freeform_speech_01.wav.1e68beda@240.safetensors"}')
    assert "CC BY-NC" in voice_credit(checkpoint)
    assert "private" not in voice_credit(checkpoint)
