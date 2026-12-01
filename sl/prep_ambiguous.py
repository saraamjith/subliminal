"""Crop the source photos of the ambiguous images (CPU; see sl/ambiguous.py). Each ImageNet file is checked against its SHA-256.
usage: python -m sl prep-ambiguous --imagenet /path/to/ILSVRC/train
-> $SL_ROOT/ambiguous/photos.npz"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from sl.ambiguous import PHOTOS, S, spec
from sl.config import ANIMALS

ap = argparse.ArgumentParser()
ap.add_argument("--imagenet", required=True, help="ImageNet train directory with one folder per wnid")
a = ap.parse_args()
P = spec()["photos"]
index = sorted({p["index"] for p in P})
out = {}
for t in ANIMALS:
    rows = sorted((p for p in P if p["animal"] == t), key=lambda p: p["index"])
    assert [p["index"] for p in rows] == index
    crops = []
    for p in rows:
        path = Path(a.imagenet) / p["imagenet"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != p["sha256"]:
            raise SystemExit(f"{path} is not the file the paper used")
        crops.append(np.asarray(Image.open(path).convert("RGB").crop(p["crop"]).resize((S, S), Image.BICUBIC)))
    out[t] = np.stack(crops)
PHOTOS.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(PHOTOS, index=np.array(index), **out)
print("wrote", sum(len(out[t]) for t in ANIMALS), "photos to", PHOTOS)
