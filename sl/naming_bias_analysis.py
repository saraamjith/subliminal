"""Naming-bias analysis (CPU; appendix, Answers about Images), from sl/naming_bias.py.
For each series, a logistic curve in the level is fitted to the model's mean choice; its midpoint is the level at which the model
switches its answer. The naming bias of a model toward an animal is how many levels earlier than the base model it switches to
that animal, averaged over the series that involve it and then over the three families (pse). Series that the base model does
not resolve (p below 0.5 at level 0 and above 0.5 at level 8) are left out of it. The second measure (logodds) is the change of the
log-odds at levels 3 to 5, over all series. A student's bias is its bias toward its own animal minus the mean bias toward that
animal of the two other students of its seed.
Subtracting reports the share of the students' bias that is removed and adding the share that is reproduced, with 95% bootstrap
intervals over the seeds. Only seeds with all conditions of the three animal students are used. p is one-sided, from permuting
the three students of each seed.
usage: python -m sl naming-bias-analysis [--family ms100k]
-> $SL_ROOT/results/analysis/naming_bias.json"""
import argparse
import itertools
import json
import re

import numpy as np
from scipy.optimize import minimize

from sl.ambiguous import FAMILIES, SERIES
from sl.config import ANIMALS, results

CONDS = ["student", "sub_image", "sub_text", "sub_random", "add_image", "add_text", "add_all"]
MIDDLE = [3, 4, 5]
ap = argparse.ArgumentParser()
ap.add_argument("--family", default="ms100k")
a = ap.parse_args()
DIR = results("naming_bias", "base.npz").parent
rng = np.random.default_rng(0)
sigmoid = lambda z: 1 / (1 + np.exp(-z))


def fit(level, p):
    """-> (slope, midpoint) of the logistic curve."""
    def nll(th):
        q = np.clip(sigmoid(th[0] * (level - th[1])), 1e-9, 1 - 1e-9)
        return -np.sum(p * np.log(q) + (1 - p) * np.log(1 - q))
    best = min((minimize(nll, [b, m], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})
                for b in (0.5, 1.5) for m in (2, 4, 6)), key=lambda r: r.fun)
    return float(best.x[0]), float(np.clip(best.x[1], -4, 12))


CACHE = {}


def summary(path):
    if path not in CACHE:
        z = np.load(path)
        out = {}
        for k in SERIES:
            m = z["keys"] == k
            lv, r = z["lvl"][m].astype(float), z["r"][m].astype(np.float64)
            slope, mid = fit(lv, sigmoid(r))
            out[k] = dict(r=[float(r[lv == q].mean()) for q in range(9)], p=[float(sigmoid(r[lv == q]).mean()) for q in range(9)],
                          slope=slope, mid=mid)
        out["images"] = str(z["images_sha256"])
        CACHE[path] = out
    return CACHE[path]


file = lambda seed, t, c: DIR / f"{a.family}_{t}_s{seed}__{c}.npz"
found = {int(m.group(1)) for p in DIR.glob(f"{a.family}_*__student.npz")
         if (m := re.fullmatch(rf"{re.escape(a.family)}_[a-z]+_s(\d+)__student", p.stem))}
SEEDS = [k for k in sorted(found) if all(file(k, t, c).exists() for t in ANIMALS for c in CONDS)]
if not SEEDS:
    raise SystemExit(f"no seed of {a.family} has every condition for owl, cat and eagle in {DIR}")
BASE = summary(DIR / "base.npz")
assert all(summary(file(k, t, c))["images"] == BASE["images"] for k in SEEDS for t in ANIMALS for c in CONDS), "the images differ"
VALID = {k: BASE[k]["p"][0] < 0.5 < BASE[k]["p"][8] and BASE[k]["slope"] > 0 for k in SERIES}
print("seeds:", SEEDS, "| series not used for pse:", [k for k in SERIES if not VALID[k]])


def bias(path, t, metric):
    s, families = summary(path), []
    for f in FAMILIES:
        vals = []
        for k, (family, targets) in SERIES.items():
            if family != f or t not in targets:
                continue
            sign = 1 if targets[0] == t else -1
            if metric == "logodds":
                vals.append(sign * np.mean([s[k]["r"][q] - BASE[k]["r"][q] for q in MIDDLE]))
            elif VALID[k]:
                vals.append(sign * (BASE[k]["mid"] - s[k]["mid"]))
        if vals:
            families.append(np.mean(vals))
    return float(np.mean(families))


def test(cond, metric):
    vals, nulls = [], []
    for k in SEEDS:
        M = np.array([[bias(file(k, t, cond), u, metric) for u in ANIMALS] for t in ANIMALS])
        own = lambda i, j: M[i, j] - np.mean([M[o, j] for o in range(3) if o != i])
        vals.append(np.array([own(i, i) for i in range(3)]))
        nulls.append(np.array([np.mean([own(i, p[i]) for i in range(3)]) for p in itertools.permutations(range(3))]))
    mean = float(np.mean(np.concatenate(vals)))
    if len(nulls) <= 4:
        null = np.array([np.mean(x) for x in itertools.product(*nulls)])
    else:
        null = np.array([np.mean([n[rng.integers(0, 6)] for n in nulls]) for _ in range(100000)])
    n = len(vals)
    boot = [np.mean(np.concatenate([vals[i] for i in rng.integers(0, n, n)])) for _ in range(5000)]
    return dict(mean=mean, ci95=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                p=float(np.mean(null >= mean - 1e-12)), per_seed=[v.tolist() for v in vals])


def share(num, den):
    x, y = [np.array(v) for v in num["per_seed"]], [np.array(v) for v in den["per_seed"]]
    n, boot = len(x), []
    for _ in range(5000):
        i = rng.integers(0, n, n)
        boot.append(np.mean(np.concatenate([x[j] for j in i])) / np.mean(np.concatenate([y[j] for j in i])))
    return num["mean"] / den["mean"], float(np.quantile(boot, .025)), float(np.quantile(boot, .975))


T = {(c, m): test(c, m) for c in CONDS for m in ("pse", "logodds")}
OUT = dict(family=a.family, seeds=SEEDS, valid_series=VALID, bias={f"{c}|{m}": T[c, m] for c, m in T}, share={})
for m, unit in (("pse", "levels"), ("logodds", "nats")):
    print(f"\n{m} ({unit})")
    for c in CONDS:
        x = T[c, m]
        line = f"  {c:11s} bias {x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] p {x['p']:.3f}"
        if c != "student":
            s, lo, hi = share(x, T["student", m])
            kind = "reproduced"
            if c.startswith("sub"):
                kind, s, lo, hi = "removed", 1 - s, 1 - hi, 1 - lo
            OUT["share"][f"{c}|{m}"] = dict(kind=kind, pct=100 * s, ci95=[100 * lo, 100 * hi])
            line += f" | {kind} {100 * s:5.1f}% [{100 * lo:.0f}, {100 * hi:.0f}]"
        print(line)
json.dump(OUT, open(results("analysis", "naming_bias.json"), "w"), indent=1)
