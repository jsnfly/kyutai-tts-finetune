"""Local, single-speaker WAV recorder. No microphone access until Record."""
import argparse
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import numpy as np
from scipy.io import wavfile
import sounddevice as sd


PROMPTS = Path(__file__).with_name("prompts.txt")
MAX_SECONDS = 29
MIC_CHECK = '„Komm mal her!“ Hast du das gehört? Ich glaube, da ist jemand an der Tür.'


def prompts(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        lang, split, text = line.split(maxsplit=2)
        if lang not in ("de", "en") or split not in ("train", "val"):
            raise ValueError(f"Expected 'de/en train/val text': {line}")
        rows.append(dict(path=f"{len(rows)+1:03}.wav", lang=lang, split=split, text=text))
    return rows


def remaining(folder, rows):
    manifest = folder / "manifest.jsonl"
    saved = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
             if line.strip()] if manifest.exists() else []
    if any(row not in rows or not (folder / row["path"]).is_file() for row in saved):
        raise ValueError("Existing manifest or WAVs differ from this script. Choose a new --output.")
    return [row for row in rows if row not in saved]


def save_take(folder, row, rate, samples):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / row["path"]
    # Exclusive creation protects previous takes, including after an interrupted save.
    with path.open("xb") as f:
        wavfile.write(f, rate, samples)
    with (folder / "manifest.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


class Recorder:
    def __init__(self, root, folder, rows):
        self.root, self.folder = root, folder
        self.pending = remaining(folder, rows)
        self.total = len(rows)
        self.calibrating = bool(self.pending)
        self.stream = None
        root.title("Read aloud")
        root.configure(bg="#f6f5ee", padx=32, pady=28)
        root.resizable(False, False)

        def label(size, color="#183c33", **kwargs):
            widget = tk.Label(root, bg="#f6f5ee", fg=color, justify="left", anchor="w",
                              font=("Helvetica", size), wraplength=680, **kwargs)
            widget.pack(fill="x")
            return widget

        self.header = label(12)
        self.progress = ttk.Progressbar(root, length=680, maximum=self.total)
        self.progress.pack(fill="x", pady=(10, 0))
        self.prompt = label(20, pady=26)
        self.status = label(12)
        self.level = ttk.Progressbar(root, maximum=100)
        self.level.pack(fill="x", pady=(8, 24))
        bar = tk.Frame(root, bg="#f6f5ee")
        bar.pack(fill="x")
        self.record = ttk.Button(bar, command=self.toggle)
        self.play = ttk.Button(bar, text="Play  ·  P", command=self.preview)
        self.save = ttk.Button(bar, text="Save & next  ·  Enter", command=self.accept)
        self.skip = ttk.Button(bar, text="Skip", command=self.skip_prompt)
        for button in (self.record, self.play, self.save, self.skip):
            button.pack(side="left", padx=(0, 10), ipady=7)
        label(10, "#52675e", text=f"Original mono WAVs  ·  {folder}", pady=12)

        def shortcut(event):
            buttons = {"space": self.record, "p": self.play, "Return": self.save}
            buttons[event.keysym].invoke()
            return "break"

        for key in ("<space>", "p", "<Return>"):
            root.bind(key, shortcut)
            # Handle shortcuts once, even when a button has keyboard focus.
            root.bind_class("TButton", key, shortcut)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.show_prompt()

    def show_prompt(self):
        self.take = None
        self.level["value"] = 0
        self.status["fg"] = "#183c33"
        done = self.total - len(self.pending)
        self.progress["value"] = done
        self.play["state"] = self.save["state"] = "disabled"
        self.record["text"] = "Record  ·  Space"
        self.save["text"] = "Continue  ·  Enter" if self.calibrating else "Save & next  ·  Enter"
        self.skip["text"] = "Skip check" if self.calibrating else "Skip"
        if self.calibrating:
            self.header["text"] = "Microphone check    /    Practice only, nothing saved"
            self.prompt["text"] = MIC_CHECK
            self.status["text"] = "Read at your normal volume, including the exclamation. Aim for −12 to −6 dBFS."
            return
        if not self.pending:
            self.header["text"] = f"{done} takes saved"
            self.prompt["text"] = "All done. You can close this window."
            self.status["text"] = str(self.folder / "manifest.jsonl")
            self.record["state"] = self.skip["state"] = "disabled"
            return
        row = self.pending[0]
        language = {"de": "German", "en": "English"}[row["lang"]]
        self.header["text"] = f"{done} of {self.total} saved    /    {language}    /    {row['split']}"
        self.prompt["text"] = row["text"]
        self.status["text"] = "Read naturally. Stop just after the last word."

    def toggle(self):
        if self.stream is not None:
            self.stop()
            return
        sd.stop()
        self.chunks, self.frames, self.peak, self.dropout = [], 0, 0, False

        def capture(data, frames, time, status):
            self.chunks.append(data[:, 0].copy())
            self.frames += frames
            self.dropout |= bool(status)
            self.peak = max(self.peak, abs(int(data.min())), int(data.max()))

        try:
            self.rate = int(sd.query_devices(kind="input")["default_samplerate"])
            self.stream = sd.InputStream(samplerate=self.rate, channels=1, dtype="int16", callback=capture)
            self.stream.start()
        except (sd.PortAudioError, ValueError) as error:
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            self.status["text"] = f"Cannot open microphone: {error}"
            return
        self.record["text"] = "Stop  ·  Space"
        self.play["state"] = self.save["state"] = self.skip["state"] = "disabled"
        self.timer = self.root.after(0, self.tick)

    def tick(self):
        if self.frames >= MAX_SECONDS * self.rate or not self.stream.active:
            self.stop()
            return
        clipped = self.peak >= 32767
        self.status["fg"] = "#a12418" if clipped else "#183c33"
        peak = 20 * np.log10(max(1, self.peak) / 32768)
        self.status["text"] = (f"●  Recording    {self.frames / self.rate:.1f} / {MAX_SECONDS} s"
                               + ("    ·    Clipping detected" if clipped else f"    ·    Peak {peak:.1f} dBFS"))
        if self.chunks:
            self.level["value"] = np.abs(self.chunks[-1].astype(float)).max() / 327.68
        self.timer = self.root.after(70, self.tick)

    def stop(self):
        self.root.after_cancel(self.timer)
        self.stream.close()
        self.stream = None
        self.record["text"] = "Retry  ·  Space"
        self.skip["state"] = "normal"
        self.take = np.concatenate(self.chunks)[:MAX_SECONDS * self.rate] if self.chunks else None
        if self.frames < 0.3 * self.rate or not self.peak:
            self.status["text"] = "No audio or take too short. Please retry."
            return
        self.play["state"] = self.save["state"] = "normal"
        warnings = []
        peak = 20 * np.log10(self.peak / 32768)
        if self.peak >= 32767:
            warnings.append("Clipping: lower the mic gain and retry. Aim for peaks near −9 dBFS.")
        elif self.calibrating and peak > -6:
            warnings.append("Too loud. Lower the mic gain and retry.")
        elif self.calibrating and peak < -12:
            warnings.append("Quiet. Raise the mic gain slightly and retry.")
        if self.dropout:
            warnings.append("Audio dropout. Please retry.")
        if self.frames >= MAX_SECONDS * self.rate:
            warnings.append("Time limit reached. Check the ending.")
        self.status["fg"] = "#a12418" if warnings else "#183c33"
        ready = "Level looks good. Enter starts the session." if self.calibrating else "Listen, retry or save."
        self.status["text"] = (f"{len(self.take)/self.rate:.1f} s   ·   Peak {peak:.1f} dBFS   ·   "
                               + (" ".join(warnings) or ready))

    def preview(self):
        try:
            sd.play(self.take, self.rate)
        except sd.PortAudioError as error:
            self.status["text"] = f"Playback failed: {error}"

    def accept(self):
        sd.stop()
        if self.calibrating:
            self.calibrating = False
            self.show_prompt()
            return
        try:
            save_take(self.folder, self.pending[0], self.rate, self.take)
        except OSError as error:
            self.status["text"] = f"Could not save: {error}"
            return
        self.pending.pop(0)
        self.show_prompt()

    def skip_prompt(self):
        sd.stop()
        if self.calibrating:
            self.calibrating = False
        else:
            self.pending.append(self.pending.pop(0))
        self.show_prompt()

    def close(self):
        if self.stream is not None:
            self.stream.close()
        sd.stop()
        self.root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--output", type=Path, default=Path("data/voice"))
    args = parser.parse_args()
    window = tk.Tk()
    Recorder(window, args.output, prompts(args.prompts))
    window.mainloop()
