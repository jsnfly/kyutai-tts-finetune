# Fine-tune Kyutai TTS 1.6B

Adapt [Kyutai's streaming DSM text-to-speech model](https://huggingface.co/kyutai/tts-1.6b-en_fr)
to a single speaker with a few minutes of recorded speech. The included prompts
focus on German pronunciation and pacing, with English examples to help retain
English. Start with a public dataset or record your own voice.

**Inference uses stock Moshi.** `export.py` merges the trained LoRA matrices
and writes the speaker tensor in Kyutai's native format. Copy the export
directory to another project and use the standard Moshi CLI or Python API.
There is no training code to install in the consuming project.

## Setup

Tested on Linux with Python 3.12, PyTorch 2.7.1, Moshi 0.2.11 and an RTX 4090.
Run commands from this directory. Use a fresh environment with an appropriate
CUDA driver. The recorder needs Tkinter and PortAudio; Whisper scoring of WAV
files needs FFmpeg (`python3-tk`, `libportaudio2`, `ffmpeg` on Debian/Ubuntu).

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

The scripts fetch the pinned Kyutai base model (~4 GB) and starting voice
from Hugging Face when needed. Whisper small (~480 MB) is cached under
`.cache/whisper/`. Each complete export takes another ~4 GB. To reuse local
files, pass `--model PATH_TO_ORIGINAL_MODEL` to preparation, training and
export, and `--voice PATH_TO_EMBEDDING.safetensors` to training. Keep the
same original base throughout. Export checks the base LM's SHA-256.

## Try it with public speech

```sh
python prepare.py
python train.py --output runs/mini
python export.py --checkpoint runs/mini/best.safetensors --output exports/mini
```

Without a manifest, preparation downloads and verifies
[Thorsten Mini](https://huggingface.co/datasets/Thorsten-Voice/TV-24kHz-2025.12-Neutral-FT-Mini).
Every tenth recording is held out (54 training, 6 validation). The original
WAVs go in `data/thorsten-mini/` and training examples in `data/prepared/`.
Use a new directory for each run and export.

For diagrams, audio examples and a step-by-step explanation of the loss,
install `ipykernel` and `matplotlib` in this environment and open
[walkthrough.ipynb](walkthrough.ipynb) after preparation. Training and export
enable the final comparison. The notebook runs in FP32 for the replay check.

## Record your own voice

```sh
python record.py
python prepare.py --manifest data/voice/manifest.jsonl --output data/voice-cache
python train.py --data data/voice-cache --output runs/voice
python export.py --checkpoint runs/voice/best.safetensors --output exports/voice
```

The recorder starts with a practice take. Aim for peaks around −12 to −6 dBFS.
Use **Space** to start/stop, **P** to play back and **Enter** to accept.
Record again to retry. Restart with the same prompts to resume. The recorder
keeps the original mono PCM WAVs, without denoising or gain normalization.
Read naturally, leave pauses inside the take and stop after the last word.
The recorder caps a take at 29 seconds. [prompts.txt](prompts.txt) has 50
prompts, including five validation examples.

You can also supply a UTF-8 JSONL manifest. Paths are relative to the manifest.
Use one speaker per run, accurate plain-text transcripts and 0.3–30 second clips.

```jsonl
{"path":"001.wav","lang":"de","split":"train","text":"Wie spät ist es?"}
{"path":"002.wav","lang":"en","split":"train","text":"It's almost time to go."}
{"path":"003.wav","lang":"de","split":"val","text":"Komm bitte mal her!"}
```

Check `rejected.json` in the prepared directory and verify that `index.json`
still includes validation clips in both languages. These files contain private
transcripts and local paths. Keep `data/`, `runs/`, `exports/` and notebook
outputs private. Only train on recordings you have permission to use.

## Use the export in another project

Use `moshi==0.2.11` with its dependencies. The CLI example below runs **inside
the export directory** and writes `tts-outputs/sample.wav`. Each export also
includes the command in its own README. Replace `exports/mini` with your own
directory as needed.

```sh
cd exports/mini
python -m moshi.run_tts --config config.json \
  --moshi-weight model.safetensors \
  --mimi-weight tokenizer-e351c8d8-checkpoint125.safetensors \
  --tokenizer tokenizer_spm_8k_en_fr_audio.model \
  --only-wav example.jsonl
```

Edit `example.jsonl` to change the text. `"voices": ["voice.wav"]` is a
Moshi voice identifier. Moshi appends `.1e68beda@240.safetensors` when looking
up the local speaker file. The speaker file contains `speaker_wavs` and no
raw audio. Use it with its matching merged model.

In Python, point the standard loader at the four local files. For example,
from the project root:

```python
import json
from pathlib import Path
import torch
from moshi.models.loaders import CheckpointInfo
from moshi.models.tts import TTSModel

folder = Path("exports/mini")
cfg = json.loads((folder / "config.json").read_text())
info = CheckpointInfo.from_hf_repo(
    "", config_path=folder / "config.json",
    moshi_weights=folder / cfg["moshi_name"],
    mimi_weights=folder / cfg["mimi_name"],
    tokenizer=folder / cfg["tokenizer_name"],
)
tts = TTSModel.from_checkpoint_info(info, device="cuda", dtype=torch.bfloat16)
voice = tts.get_voice_path(str(folder / "voice.wav"))
script = tts.prepare_script(["Komm her! Ich möchte dir etwas zeigen."])
attrs = tts.make_condition_attributes([voice])
with torch.no_grad():
    result = tts.generate([script], [attrs])
    frames = torch.cat(result.frames[tts.delay_steps:], dim=-1)
    audio = tts.mimi.decode(frames[:, 1:])[0, 0].cpu().numpy()
    sample_rate = tts.mimi.sample_rate  # 24 kHz
```

For an existing Moshi app, keep its generation and streaming code. Change the
checkpoint paths and selected voice. The model architecture, tokenizer, Mimi,
text preprocessing and inference state machine stay the same. A training file
such as `best.safetensors` contains only the updates and the learned voice.
Export combines each `W + 2 B A` in FP32 and rounds to the original weight
dtype. Rounding can affect generation, so separate and merged adapters need
not produce identical audio.

## Training details

- **Word timing.** `prepare.py` uses OpenAI Whisper's `find_alignment` on
  the supplied transcript and a 16 kHz copy of the recording. Attention and
  dynamic time warping give approximate word starts. You can provide `starts`
  in the manifest (seconds from the original WAV, one per Moshi script entry)
  to bypass Whisper. This is word alignment, with no phoneme labels.
- **Audio and text.** Mimi uses 24 kHz audio, 32 codebooks and 80 ms frames.
  Preparation measures frame variance to ignore constant microphone offsets,
  trims quiet edges and preserves internal pauses. `dsm.py` drives Moshi's
  `StateMachine.process` with the aligned starts. When the padding limit would
  force a boundary early, it can move the preceding training label later to
  share the error. Shifts over five frames (400 ms) from the original targets
  and transcripts that cannot fit are excluded. The 16-frame DSM delay is
  separate from the two-frame acoustic codebook delay.
- **Optimization.** Defaults: 60 steps, batch 4, rank 16, LoRA learning rate
  `5e-5`, speaker learning rate `0.01`. Only temporal self-attention and
  feed-forward adapters and one speaker tensor are trainable. The objective
  adds semantic and acoustic cross-entropy plus half the word-action loss.
  Use `--rank 0` for speaker-only training. If memory is tight try `--batch 2`
  or `--checkpointing`. Earlier runs used roughly 7–13 GiB of allocated GPU
  memory depending on clip lengths.
- **Selection.** `train.py` logs to `loss.jsonl`, evaluates every 20 steps
  and writes `last.safetensors`. `best.safetensors` is saved only if validation
  improves over step zero. With no validation set or no improvement, inspect
  the loss and use `last.safetensors` for listening if appropriate.

## Listening and regression checks

Run these commands from the project root. For paired tests, keep batch
composition and the sampling seed the same. Omit `--data` on both short runs
to use the twelve German sentences in `experiments/german-test.txt`.

```sh
python -m experiments.replay
python -m experiments.listen --data data/prepared --output runs/before
python -m experiments.listen --data data/prepared --model exports/mini --output runs/after
python -m experiments.score runs/before runs/after
python -m experiments.listen --stories --model exports/mini --output runs/stories
python -m experiments.score_longform runs/stories
```

Replay compares greedy streaming logits against teacher forcing on the same
history in FP32. `--bf16` reports numerical drift. The listening tests write
WAVs and timing metadata. For test WAVs only, peaks above full scale trigger
rescaling to 98% to avoid extra clipping.

In a small earlier experiment using EARS p033, German short-sentence Whisper
word error rate improved from 12.0% to 5.6% after Thorsten adaptation, while
the extended German story went from 2.9% to 4.5%. These are exploratory
measurements with a different starting voice. German vowels, expressive
pauses and long-form loudness can still vary. Listen for speaker similarity,
pronunciation and English retention; ASR scores alone cannot measure them.

## Sources and permissions

- [Kyutai DSM paper, §3.3](https://arxiv.org/abs/2509.08753),
  [Moshi](https://github.com/kyutai-labs/moshi) and
  [Kyutai TTS 1.6B](https://huggingface.co/kyutai/tts-1.6b-en_fr)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Retain
  attribution, link the license and identify modifications when sharing a
  model. The export includes a starting attribution note.
- The default speaker initialization is `voice-donations/0a67.wav` from
  [Kyutai TTS voices](https://huggingface.co/kyutai/tts-voices),
  [Unmute Voice Donation Project](https://unmute.sh/voice-donation)
  (Václav Volhejn, 2025, CC0). The Thorsten Mini example is CC0.
- Kyutai lists the [EARS](https://sp-uhh.github.io/ears_dataset/) voices,
  including p033, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
  Attribution does not grant commercial permission for that material.
  Check the source terms for any custom initialization, recordings and intended
  use. Exporting an existing checkpoint does not change its provenance.
