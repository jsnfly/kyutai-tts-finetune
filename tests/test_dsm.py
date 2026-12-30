"""CPU tests; full checkpoint parity is exercised separately by replay.py."""
from types import SimpleNamespace

import pytest
import torch

from dsm import IGNORE, pack, schedule
from adapters import losses
from train import batch
from moshi.models.tts import Entry, StateMachine, TokenIds


def machine():
    return StateMachine(TokenIds(8001), second_stream_ahead=2, max_padding=8)


def test_actions_and_lookahead():
    entries = [Entry([1, 21], "A"), Entry([22], "B"), Entry([23], "C")]
    mux, actions, actual = schedule(machine(), entries, [2, 3, 5], 8, 11)
    assert actual == [2, 4, 5, 8]  # "B" must wait for "A" to finish.
    assert mux.tolist() == [3, 3, 8002, 21 + 24 * 8001, 8023, 8024, 3, 3, 8004, 3, 3]
    assert actions.tolist() == [3, 3, 0, 3, 0, 0, 3, 3, 0, IGNORE, IGNORE]


def test_bad_timing():
    with pytest.raises(ValueError):
        schedule(machine(), [Entry([1], "A")], [], 5, 8)
    with pytest.raises(ValueError):
        schedule(machine(), [Entry([1, 2, 3], "A")], [2], 3, 4)


def test_pack_delays_and_batch_padding():
    tts = SimpleNamespace(n_q=2, delay_steps=16, machine=machine(),
                          lm=SimpleNamespace(delays=[0, 0, 2]))
    items = []
    for n in (6, 9):
        audio = torch.arange(2 * n).reshape(2, n)
        codes, actions, _ = pack(tts, [Entry([1, 37], "A")], [2], n, audio)
        assert (codes[1:, :16] == -1).all()
        assert torch.equal(codes[1:, 16:-2], audio)
        assert (codes[1:, -2:] == -1).all()
        items.append(dict(codes=codes, actions=actions))
    codes, actions = batch(items, "cpu")
    assert codes.shape == (2, 3, 27)
    assert (codes[0, :, -3:] == -1).all()
    assert (actions[0, -3:] == IGNORE).all()


def test_pack_shares_pause_drift_without_changing_machine():
    tts = SimpleNamespace(n_q=2, delay_steps=16, machine=machine(),
                          lm=SimpleNamespace(delays=[0, 0, 2]))
    entries = [Entry([1, 21], "A"), Entry([22], "B."), Entry([23], "C")]
    requested = [2, 6, 21]
    codes, actions, actual = pack(tts, entries, requested, 25, torch.zeros(2, 27))
    assert requested == [2, 6, 21]
    assert actual == [2, 9, 18, 25]  # 6 frames of excess → +3 and −3.
    mux, labels, _ = schedule(tts.machine, entries, actual[:-1], 25, codes.shape[-1])
    assert torch.equal(mux, codes[0]) and torch.equal(labels, actions)


def test_invalid_logits_never_enter_loss_or_gradients():
    codes = torch.tensor([[[8002, 3], [1, -1], [2, -1]]])
    logits = torch.zeros(1, 2, 2, 4)
    logits[:, :, 1] = torch.nan
    logits.requires_grad_()
    out = SimpleNamespace(logits=logits, mask=codes[:, 1:] >= 0,
                          text_mask=codes[:, :1] >= 0, text_logits=torch.zeros(1, 1, 2, 4))
    values = losses(out, codes, torch.tensor([[0, IGNORE]]))
    torch.testing.assert_close(values, torch.full((3,), 4.).log())
    values.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert not logits.grad[:, :, 1].any()


def test_longform_transcript_alignment():
    from experiments.score_longform import align
    assert align(["eins", "zwei", "drei"], ["eins", "drei"]) == [(1, "del", "zwei", "")]
    assert align(["eins"], ["eins", "zwei"]) == [(0, "ins", "", "zwei")]
    assert align(["eins", "zwei"], ["eins", "drei"]) == [(1, "sub", "zwei", "drei")]


def test_internal_pause_excludes_silent_edges(tmp_path):
    import numpy as np
    from scipy.io import wavfile
    from experiments.score_longform import acoustic_stats
    path = tmp_path / "test.wav"
    sound = np.full(24000, 2048, dtype=np.int16)
    sound[::2] *= -1
    silence = np.full(24000, 300, dtype=np.int16)
    wavfile.write(path, 24000, np.concatenate([silence, sound, silence[:12000], sound, silence]))
    assert acoustic_stats(path)["longest_pause"] == 0.5


def test_preparation_preserves_internal_quiet_audio():
    import numpy as np
    from prepare import frame_audio

    tts = SimpleNamespace(mimi=SimpleNamespace(sample_rate=24000, frame_rate=12.5),
                          machine=machine(), final_padding=4, lm=SimpleNamespace(delays=[0, 0, 2]))
    # One quiet frame between words and a long quiet tail. Only the tail can shorten.
    wav = np.repeat(np.array([.1, .0001, -.2, 0, 0, 0, 0], dtype=np.float32), 1920)
    wav[::2] *= -1
    padded, starts, end, trim = frame_audio(wav, [0, .16], tts)
    assert (starts, end, trim) == ([2, 4], 5, 0)
    np.testing.assert_array_equal(padded, np.pad(wav[:3 * 1920], 2 * 1920))
    with pytest.raises(ValueError, match="No speech"):
        frame_audio(np.zeros_like(wav), [0], tts)


def test_record_button_margins_and_immediate_speech():
    import numpy as np
    from prepare import frame_audio

    tts = SimpleNamespace(mimi=SimpleNamespace(sample_rate=24000, frame_rate=12.5),
                          machine=machine(), final_padding=4, lm=SimpleNamespace(delays=[0, 0, 2]))
    # Room tone is around −40 dBFS, above the old fixed threshold. The two
    # quieter frames on each side of the strong speech should still be kept.
    frames = [.01] * 5 + [.02, .03, .4, .4, -.4, .03, .02] + [.01] * 7
    wav = np.repeat(np.array(frames, dtype=np.float32), 1920)
    wav[::2] *= -1
    padded, starts, end, trim = frame_audio(wav, [0, .72], tts)
    assert (starts, end, trim) == ([2, 6], 7, 5)
    np.testing.assert_array_equal(padded[2 * 1920:], wav[5 * 1920:12 * 1920])
    quick = wav[7 * 1920:10 * 1920]
    padded, starts, end, trim = frame_audio(quick, [0, .16], tts)
    assert (starts, end, trim) == ([2, 4], 5, 0)
    np.testing.assert_array_equal(padded, np.pad(quick, 2 * 1920))

    # A quiet take with a DC offset louder than the quiet frames. Keep the
    # actual waveform intact, including the offset, and ignore the padded edge.
    biased = (wav * .1 + .009)[:-900]
    padded, starts, end, trim = frame_audio(biased, [0, .72], tts)
    assert (starts, end, trim) == ([2, 6], 7, 5)
    np.testing.assert_array_equal(padded[2 * 1920:], biased[5 * 1920:12 * 1920])


def test_bilingual_recording_resume(tmp_path):
    import json
    import numpy as np
    from scipy.io import wavfile
    from record import PROMPTS, prompts, remaining, save_take

    rows = prompts(PROMPTS)
    assert {(r["lang"], r["split"]) for r in rows} == {
        ("de", "train"), ("en", "train"), ("de", "val"), ("en", "val")}
    assert len({r["text"] for r in rows}) == len(rows)
    # Save out of order, as if earlier prompts were skipped.
    row = next(r for r in rows if r["lang"] == "en" and r["split"] == "val")
    samples = np.arange(-16000, 16000, dtype=np.int16)
    save_take(tmp_path, row, 48000, samples)
    assert json.loads((tmp_path / "manifest.jsonl").read_text()) == row
    assert remaining(tmp_path, rows) == [r for r in rows if r != row]
    with pytest.raises(FileExistsError):
        save_take(tmp_path, row, 48000, -samples)
    rate, saved = wavfile.read(tmp_path / row["path"])
    assert rate == 48000
    np.testing.assert_array_equal(samples, saved)


@pytest.mark.parametrize("peak", [.5, 2.])
def test_synth_preserves_peak_ratios(peak):
    import numpy as np
    from experiments.listen import decode_result

    wave = torch.tensor([[[peak, -peak * .75, 0.]]])
    tts = SimpleNamespace(delay_steps=0, final_padding=0, lm=SimpleNamespace(delays=[0]),
                          mimi=SimpleNamespace(decode=lambda codes: wave))
    result = SimpleNamespace(end_steps=[1], frames=[torch.zeros(1, 2, 1)])
    pcm = next(decode_result(tts, result))
    assert pcm.dtype == np.int16
    assert 0 < pcm[0] < 32767
    assert abs(pcm[1] + .75 * pcm[0]) < 1
    if peak < 1:
        assert pcm[0] == round(peak * 32767)
