#!/usr/bin/env python3
"""
Helper for get_stock_voice.py --design (runs inside the GPU venv).
Generates the WHOLE reference text in ONE pass, so it is one consistent voice
(splitting into sentences would invent a new voice for every sentence),
then normalises the volume.

  .venv-fastqwen/bin/python design_voice.py --design "..." --text "..." --out a.wav [--seed 3] [--gpu 0]
"""
import argparse
import os
import sys
import types
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", nargs="+", required=True, help="one or more output files (= candidates)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--backend", default="fastqwen", choices=["fastqwen", "qwen"])
    a = ap.parse_args()

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    import numpy as np
    import torch
    import tts_gpu

    opts = types.SimpleNamespace(
        clone=None, design=a.design, speaker=None, instruct=None, size="1.7B",
        model=None, ref_text=None, chunk_size=8)
    device = "cpu" if a.gpu == "cpu" else f"cuda:{a.gpu}"
    print(f"[design] loading VoiceDesign model on {device} ...", file=sys.stderr)
    backend = tts_gpu.BACKENDS[a.backend](device, opts)
    if hasattr(backend, "thread_init"):
        backend.thread_init()

    for i, out in enumerate(a.out):
        seed = a.seed + i
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        parts = []
        for chunk in backend.stream(a.text):          # one call = one voice
            if hasattr(chunk, "detach"):
                chunk = chunk.detach().float().cpu().numpy()
            parts.append(np.asarray(chunk, dtype=np.float32).reshape(-1))
        audio = np.concatenate(parts)
        peak = float(np.max(np.abs(audio))) or 1.0
        audio = audio * (0.89 / peak)                 # normalise to about -1 dBFS
        pad = np.zeros(int(backend.sr * 0.3), dtype=np.float32)
        audio = np.concatenate([pad[: len(pad) // 3], audio, pad])
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(backend.sr)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        print(f"[design] {out}  (seed {seed}, {len(audio) / backend.sr:.1f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
