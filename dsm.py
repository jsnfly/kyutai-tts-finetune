"""Shared Kyutai DSM 1.6B loading and single-speaker training sequence construction."""
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

os.environ.setdefault("NO_TORCH_COMPILE", "1")
from moshi.models.loaders import CheckpointInfo
from moshi.models.tts import TTSModel

BASE = "kyutai/tts-1.6b-en_fr"
REVISION = "f65439609986c392cb12df63938abcc550c3fb15"
VOICE = "voice-donations/0a67.wav.1e68beda@240.safetensors"
VOICE_REVISION = "323332d33f997de8394f24a193e1a76df720e01a"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IGNORE = -100


class TimingOverflow(ValueError):
    """The state machine could not consume all subwords in this clip."""


def initial_voice():
    return Path(hf_hub_download("kyutai/tts-voices", VOICE, revision=VOICE_REVISION))


def base_folder():
    config = Path(hf_hub_download(BASE, "config.json", revision=REVISION))
    raw = json.loads(config.read_text())
    for key in ("moshi_name", "mimi_name", "tokenizer_name"):
        hf_hub_download(BASE, raw[key], revision=REVISION)
    return config.parent


def load_model(folder=None, device=DEVICE, fp32=False):
    folder = folder or base_folder()
    config = folder / "config.json"
    raw = json.loads(config.read_text())
    info = CheckpointInfo.from_hf_repo(
        "", config_path=config, moshi_weights=folder / raw["moshi_name"],
        mimi_weights=folder / raw["mimi_name"], tokenizer=folder / raw["tokenizer_name"],
    )
    dtype = torch.float32 if fp32 or device == "cpu" else torch.bfloat16
    tts = TTSModel.from_checkpoint_info(info, device=device, dtype=dtype)
    if tts.machine.second_stream_ahead != 2 or tts.n_q != 32 or tts.delay_steps != 16:
        raise ValueError("Expected the two-word lookahead DSM TTS 1.6B checkpoint")
    tts.mimi.requires_grad_(False)
    tts.lm.requires_grad_(False)
    return tts


def schedule(machine, entries, starts, end, length):
    """Run the actual inference machine against desired word onset frames.

    The machine may defer an onset while subwords are queued or force one
    after max_padding frames. Supervise the action that actually took place.
    """
    if not entries or len(entries) != len(starts) or any(not e.tokens for e in entries):
        raise ValueError("Need one start per nonempty word; pauses/SSML are unsupported")
    if starts[0] < 0 or starts != sorted(starts) or not starts[-1] < end < length:
        raise ValueError("Invalid word or terminal frame")
    state = machine.new_state(entries)
    ids = machine.token_ids
    text, actions = [], []
    for step in range(length):
        done = state.end_step is not None
        i = len(state.consumption_times)
        target = starts[i] if i < len(starts) else end
        request = ids.new_word if step >= target and not done else ids.pad
        token, consumed = machine.process(step, state, request)
        text.append(token)
        boundary = consumed or step == state.end_step
        action = ids.new_word if boundary else ids.pad
        actions.append(IGNORE if done else action)
    if state.end_step is None:
        raise TimingOverflow("Transcript too dense to fit the provided frames")
    actual = state.consumption_times + [state.end_step]
    return torch.tensor(text), torch.tensor(actions), actual


def pack(tts, entries, starts, end, audio):
    """Audio is [Q, T] with *no* delays. LM.forward handles codebook shifts."""
    if audio.ndim != 2 or audio.shape[0] != tts.n_q:
        raise ValueError("Wrong number of Mimi codebooks")
    # Let the final acoustic targets see their full context, even for batch size 1.
    audio = F.pad(audio.cpu().long(), (tts.delay_steps, max(tts.lm.delays)), value=-1)
    # If two onsets are too far apart, the machine forces the next word early.
    # Share that timing error between the two labels instead of putting it all
    # on the following word. The first onset is fixed by initial_padding.
    targets = list(starts)
    for i in range(1, len(entries) - 1):
        gap_limit = max(tts.machine.max_padding + 1, len(entries[i].tokens))
        excess = starts[i + 1] - starts[i] - gap_limit
        targets[i] += max(0, excess // 2)
    text, actions, actual = schedule(tts.machine, entries, targets, end, audio.shape[1])
    return torch.cat([text[None], audio]), actions, actual
