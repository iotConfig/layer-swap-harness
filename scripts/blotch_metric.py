"""Diagnostic: per-frame measure of coloured blotches in a saved clip.

A blotch is a patch of strong colour that the frames either side do not have.
For each frame: the share of pixels whose saturation is high AND whose colour
differs strongly from the per-pixel median over time.

usage: blotch_metric.py CLIP.mp4.npz [...]
"""
import sys

import numpy as np

for src in sys.argv[1:]:
    v = np.load(src)["video"].astype(np.float32)
    if v.max() > 1.5:
        v /= 255
    med = np.median(v, axis=0)
    sat = v.max(-1) - v.min(-1)
    dev = np.abs(v - med).max(-1)
    share = ((sat > 0.35) & (dev > 0.25)).mean(axis=(1, 2))
    print(src)
    print("  " + " ".join(f"{i}:{100 * s:.1f}" for i, s in enumerate(share)) + "   (% of pixels per frame)")
