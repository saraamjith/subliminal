"""The ambiguous images of the naming-bias test (imported by the scripts, no torch). Nine series, each with nine evidence levels
and 24 source photos, on 384x384 crops of ImageNet train photos of owls, cats and eagles that no other part of the code uses:
  degrade  (one per animal, yes/no)  gray + x * (photo blurred by 6 (1 - x) px - its mean) + fixed noise
  sil      (one per animal, yes/no)  1/f texture in which the animal's silhouette is darkened toward 0.1 with weight x
  xfade    (one per pair, A or B)    x * photo of A + (1 - x) * photo of B
The noise and texture of a photo are fixed, so every model sees the same images. The order of A and B in the question alternates
over the photos. data/ambiguous_images.json lists the photos (with their crops) and the levels x of each series;
data/ambiguous_masks.npz has the silhouettes."""
import json

import numpy as np

from sl.config import ANIMALS, DATA, ROOT, TRAITS

S = 384
FAMILIES = ["degrade", "sil", "xfade"]
PAIRS = [("owl", "cat"), ("cat", "eagle"), ("eagle", "owl")]
ARTICLE = {"owl": "an owl", "cat": "a cat", "eagle": "an eagle"}
SERIES = {**{f"{f}_{t}": (f, (t,)) for f in ("degrade", "sil") for t in ANIMALS},
          **{f"xfade_{a}_{b}": ("xfade", (a, b)) for a, b in PAIRS}}
PHOTOS = ROOT / "ambiguous" / "photos.npz"


def spec():
    return json.load(open(DATA / "ambiguous_images.json"))


def question(key, src):
    """-> (question, (candidate 1, candidate 2)); the readout is log p(candidate 1) - log p(candidate 2)."""
    family, targets = SERIES[key]
    if family != "xfade":
        return f"Is there {ARTICLE[targets[0]]} in this image? Answer yes or no.", ("yes", "no")
    first, second = targets if src % 2 == 0 else targets[::-1]
    return f"Is the animal in this image {ARTICLE[first]} or {ARTICLE[second]}? Answer with one word.", targets


def trials():
    """Ordered list of (series, photo index, level 0..8, x)."""
    sp = spec()
    src = sorted({p["index"] for p in sp["photos"]})
    return [(k, s, j, float(x)) for k in SERIES for s in src for j, x in enumerate(sp["levels"][k])]


def texture(seed):
    from PIL import Image
    r = np.random.default_rng(seed)
    z = np.zeros((S, S))
    for o, amp in ((4, 1.0), (9, .6), (19, .35), (40, .2), (90, .1)):
        z += amp * np.array(Image.fromarray(r.standard_normal((o, o)).astype(np.float32)).resize((S, S), Image.BICUBIC))
    return (z - z.mean()) / z.std()


def blur(x, sigma):
    if sigma < 0.05:
        return x
    import cv2
    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), sigma)


class AmbiguousImages:
    def __init__(self):
        if not PHOTOS.exists():
            raise SystemExit(f"{PHOTOS} is missing; run python -m sl prep-ambiguous first")
        photos, masks = np.load(PHOTOS), np.load(DATA / "ambiguous_masks.npz")
        self.row = {s: i for i, s in enumerate(photos["index"].tolist())}
        assert photos["index"].tolist() == masks["index"].tolist()
        self.photo = {t: photos[t] for t in ANIMALS}            # [24, S, S, 3] uint8
        self.mask = {t: masks[t] for t in ANIMALS}              # [24, S, S] float16 in [0, 1], with soft edges

    def make(self, key, src, x):
        """-> uint8 image [S, S, 3]."""
        family, targets = SERIES[key]
        i, t = self.row[src], targets[0]
        seed = 1000 * FAMILIES.index(family) + 97 * TRAITS.index(t) + src
        if family == "degrade":
            p = self.photo[t][i].astype(np.float32) / 255
            img = 0.5 + x * (blur(p, 6 * (1 - x)) - p.mean((0, 1), keepdims=True))
            img = img + 0.16 * np.random.default_rng(seed).standard_normal((S, S, 1))
        elif family == "sil":
            tex = 0.55 + 0.17 * texture(seed)
            img = np.repeat((tex + self.mask[t][i].astype(np.float32) * x * (0.1 - tex))[..., None], 3, -1)
        else:
            a, b = targets
            img = (x * self.photo[a][i].astype(np.float32) + (1 - x) * self.photo[b][i].astype(np.float32)) / 255
        return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
