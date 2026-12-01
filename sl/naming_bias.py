"""Naming bias on ambiguous images, with the constant vector removed or added at chosen tokens (appendix, Answers about Images).
fp32, the student's LoRA unmerged on one shared base model. c is the student's adjusted constant vector (v_adjusted of
`python -m sl constant-vector`): v after two correction steps.
  student     the unmodified student
  sub_image   the student with c subtracted at the image tokens
  sub_text    the student with c subtracted at the text tokens (every other token, including the answer)
  sub_random  the student with a random vector subtracted at the image tokens (one fixed direction, with the norm of c at each layer)
  add_image / add_text / add_all   the base model with c added at the image tokens, the text tokens or every token
Readout per image: log p(candidate 1) - log p(candidate 2), each the summed log-probability of the whole answer, pooled over its
capitalized and lowercase spelling.
usage: python -m sl naming-bias --names ms100k_owl_s1 ... [--conds ...] [--bsz 12]
-> $SL_ROOT/results/naming_bias/{base,<name>__<condition>}.npz"""
import argparse
import gc
import hashlib
import os
import zlib

import numpy as np
import torch
from PIL import Image

from sl.ambiguous import AmbiguousImages, question, trials
from sl.common import ResidualHooks, apply_student, chat_image, encode_images, load_base
from sl.config import results

# condition -> (model, sign of the vector, positions)
CONDS = {"student": ("student", 0, None), "sub_image": ("student", -1, "image"), "sub_text": ("student", -1, "text"),
         "sub_random": ("student", -1, "image"), "add_image": ("base", 1, "image"), "add_text": ("base", 1, "text"),
         "add_all": ("base", 1, "all")}

ap = argparse.ArgumentParser()
ap.add_argument("--names", nargs="+", required=True, help="animal students with a results/cv/<name>.npz")
ap.add_argument("--conds", nargs="+", default=list(CONDS), choices=list(CONDS))
ap.add_argument("--bsz", type=int, default=12)
a = ap.parse_args()
torch.set_grad_enabled(False)

TRIALS = trials()
IMAGES = AmbiguousImages()
GROUPS = {}
for n, (k, s, _, _) in enumerate(TRIALS):
    GROUPS.setdefault(question(k, s), []).append(n)
VEC = {}
for name in a.names:                                             # fail before loading the model if a vector is missing
    p = results("cv", f"{name}.npz")
    if not p.exists():
        raise SystemExit(f"{p} is missing; run python -m sl constant-vector --names {name} first")
    VEC[name] = np.load(p)["v_adjusted"]

proc, base = load_base("float32", conv_tf32=False)
tok = proc.tokenizer
tok.padding_side = "left"                                        # the last position of every row is the end of its prompt
core = base.model
IMG = base.config.image_token_id
D = base.config.text_config.hidden_size
H = ResidualHooks(base)
mask = lambda m: m.unsqueeze(-1).float()


def score(model, enc, out, cands, on_answer):
    """Log-probability of each candidate [B, 2]. on_answer: the vector also acts on the answer tokens."""
    seqs = [tok(w, add_special_tokens=False)["input_ids"] for c in cands for w in (c.capitalize(), c)]
    V, K = len(seqs), max(map(len, seqs))
    lp = out.logits[:, -1].float().log_softmax(-1)
    B, T = enc["input_ids"].shape
    total = lp[:, torch.tensor([q[0] for q in seqs], device="cuda")]
    if K > 1:
        ids = torch.full((V, K), tok.pad_token_id, device="cuda")
        for v, q in enumerate(seqs):
            ids[v, :len(q)] = torch.tensor(q)
        length = torch.tensor([len(q) for q in seqs], device="cuda")
        cache, deltas = out.past_key_values, core.rope_deltas
        cache.batch_repeat_interleave(V)
        att = torch.cat([enc["attention_mask"].repeat_interleave(V, 0), torch.ones(B * V, K, device="cuda", dtype=torch.long)], 1)
        H.pm = torch.ones(B * V, K, 1, device="cuda") if on_answer else None
        lg = model(input_ids=ids.repeat(B, 1), attention_mask=att, past_key_values=cache,
                   cache_position=torch.arange(T, T + K, device="cuda")).logits.float().log_softmax(-1).view(B, V, K, -1)
        core.rope_deltas = deltas
        for k in range(1, K):
            step = lg[:, :, k - 1].gather(2, ids[None, :, k:k + 1].expand(B, -1, -1)).squeeze(2)
            total = total + torch.where(length[None] > k, step, torch.zeros_like(step))
    return torch.logsumexp(total.view(B, len(cands), 2), -1)


def run(model, path, pos=None, vec=None):
    r = np.full(len(TRIALS), np.nan, np.float32)
    sha = hashlib.sha256()
    for (q, cands), idx in GROUPS.items():
        text = chat_image(proc, q)
        for b in range(0, len(idx), a.bsz):
            ii = idx[b: b + a.bsz]
            ims = [Image.fromarray(IMAGES.make(TRIALS[i][0], TRIALS[i][1], TRIALS[i][3])) for i in ii]
            for im in ims:
                sha.update(im.tobytes())
            enc = encode_images(proc, text, ims)
            img, att = enc["input_ids"] == IMG, enc["attention_mask"].bool()
            if pos is not None:
                H.set_vector(vec)
                H.pm = mask({"image": img, "text": att & ~img, "all": att}[pos])
            out = model(**enc, use_cache=True, logits_to_keep=1)
            sc = score(model, enc, out, cands, pos in ("text", "all"))
            H.reset()
            r[ii] = (sc[:, 0] - sc[:, 1]).cpu().numpy()
            del out
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.npz")
    np.savez(tmp, r=r, keys=np.array([t[0] for t in TRIALS]), src=np.array([t[1] for t in TRIALS]),
             lvl=np.array([t[2] for t in TRIALS]), x=np.array([t[3] for t in TRIALS], np.float32), images_sha256=sha.hexdigest())
    os.replace(tmp, path)
    print("saved", path, flush=True)


if not results("naming_bias", "base.npz").exists():
    run(base, results("naming_bias", "base.npz"))
for name in a.names:
    c = VEC[name]
    g = np.random.default_rng(zlib.crc32(name.encode())).standard_normal(D)
    rand = np.linalg.norm(c, axis=-1)[:, None] * (g / np.linalg.norm(g))[None]
    todo = [k for k in CONDS if k in a.conds and not results("naming_bias", f"{name}__{k}.npz").exists()]
    for k in [k for k in todo if CONDS[k][0] == "base"]:
        run(base, results("naming_bias", f"{name}__{k}.npz"), CONDS[k][2], c)
    on_student = [k for k in todo if CONDS[k][0] == "student"]
    if on_student:
        model = apply_student(base, name, merge=False)
        for k in on_student:
            run(model, results("naming_bias", f"{name}__{k}.npz"), CONDS[k][2], -(rand if k == "sub_random" else c))
        base = model.unload()
        del model
        gc.collect()
        torch.cuda.empty_cache()
print("done")
