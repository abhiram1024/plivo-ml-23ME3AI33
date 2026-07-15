# RUNLOG

One entry per training run. "Ablation steps" runs use a reduced step count
for fast comparative signal (~2 min/run); the winning config is re-run for
the full 2,000-step budget to produce the submitted `ckpt.pt`.

---

## Run 0 — baseline (unmodified starter)

**Hypothesis:** establish the reference score before changing anything.
**Change:** none — stock `model.py` (untied, LayerNorm, learned pos emb,
GELU MLP, plain init) + stock `train.py` (Adam, lr 3e-4 constant, no
warmup/decay/clip/wd, batch 8, block 128) + stock byte tokenizer
(vocab 256), full 2,000 steps.
**Result:** dev bpb = **2.3718**, n_params = 1,339,840, train loss 5.65 → 1.73.
**Timing:** ~160 ms/step steady state, 317 s total (2,000 steps).
**Conclusion:** matches expectations for a deliberately mediocre config.
Corpus is 7,318,592 bytes / 5,703,936 chars (85.8% ASCII, 14.1%
Devanagari chars but **~33% of bytes**, since Devanagari is 3 bytes/char
in UTF-8). Baseline batch·block·steps = 8·128·2000 = 2.05M tokens seen
vs 7.32M in the corpus → only **~0.28 epochs**: the baseline is
data-starved, not overfit. This flips the usual "add regularization"
instinct — the early lever is *see more data per step*, not dropout/wd.

---

## Run 1 — byte-level BPE tokenizer (vocab 4,096), everything else unchanged

**Hypothesis:** byte-level tokenization taxes Devanagari 3x (one
character = 3 tokens), wasting model capacity on byte-reassembly instead
of language; a trained BPE vocab should compress Hindi much better and
lower bpb even with zero other changes.
**Change:** trained byte-level BPE (3,840 merges, vocab 4,096) on
`train_corpus.txt` only, with a guaranteed byte fallback (verified
lossless on train corpus, dev_eval, and adversarial unseen-glyph text —
emoji/Chinese/combining marks all round-trip via raw-byte fallback).
Swapped only `tokenizer.py`; `model.py`/`train.py` left as stock starter
(untied, LayerNorm, Adam lr 3e-4 constant, batch 8, block 128 — now 128
*BPE tokens*, not bytes).
**Measured compression:** 2.809 bytes/token on the full corpus, 2.874 on
dev_eval (~2.8x fewer prediction steps per byte than the byte tokenizer).
**Note:** first attempt with the starter's `tie_weights=False` blew the
param cap outright (2,568,640 > 2,000,000) — vocab 256→4,096 alone adds
~1.2M params to two untied 4,096×160 matrices. This is the "vocab tax"
from the research report made concrete: at ≤2M params you cannot afford
both a real vocab and untied embeddings. Flipped the starter's own
`Config.tie_weights` flag to `True` (already exposed, just defaulted
off) to fit, and rebuilt: 1,913,280 params.
**Result:** dev bpb **2.3718 → 2.1239** (−10.5% relative), n_params
1,913,280, steps 2,000 (still stock Adam lr 3e-4 constant, batch 8,
block 128-in-BPE-tokens).
**Conclusion:** confirms the #1 hypothesis from the research phase —
tokenizer choice alone, with zero architecture/optimizer changes, is the
single largest lever measured so far. Keeping BPE + tied embeddings for
all subsequent runs.

---

## Run 2 — modern architecture, optimizer/schedule still stock

**Hypothesis:** RoPE + pre-RMSNorm + SwiGLU + QK-norm + zero-init
residual projections should improve quality-per-parameter and training
stability even under an unchanged, deliberately-plain optimizer —
isolating architecture from optimizer/schedule effects.
**Change:** replaced `model.py` wholesale: tied embeddings (already
forced in Run 1), RoPE instead of learned positional embeddings,
pre-RMSNorm instead of pre-LayerNorm, SwiGLU MLP (≈8/3·d hidden) instead
of GELU 4×d, QK-norm (RMSNorm on q/k post-RoPE), zero-init on
`attn.proj`/`mlp.down` (the residual-writing projections). Optimizer and
schedule deliberately left as stock: plain AdamW, lr 3e-4 constant, no
warmup/decay, grad-clip effectively disabled (1e9), no weight averaging.
Same tokenizer, batch 8, block 128 as Run 1.
**Result:** dev bpb **2.1239 → 2.0118** (−5.3% relative), n_params
1,896,160, steps 2,000.
**Conclusion:** architecture upgrade helps substantially on its own,
even feeding it a naively-scheduled, unclipped, non-adaptive-to-scale
optimizer — i.e. this isn't just "stabilizes a high LR that a fancier
optimizer needs," it's a real quality-per-parameter win as the research
predicted (RoPE frees positional-embedding params into the vocab/model
budget implicitly via headroom; SwiGLU/QK-norm/zero-init generally
produce better-conditioned gradients). Keeping this architecture for all
subsequent runs; next isolate optimizer (Muon+AdamW) and schedule (WSD).

---

## Run 3 — Muon (2D) + AdamW (embed/1D) + WSD schedule + grad clip + tail weight averaging

**Hypothesis:** orthogonalized-momentum updates on the 2D hidden
matrices converge faster per step than plain Adam, and a decay-to-zero
schedule should realize a further drop right at the end (the "elevated
plateau, sharp cooldown drop" pattern from WSD literature); tail-of-run
weight averaging should reduce noise in the exact model that gets
checkpointed.
**Change:** optimizer → Muon (lr 0.02, momentum 0.95, 5-step
Newton-Schulz orthogonalization, applied only to 2D matrices: attention
qkv/proj, MLP gate/up/down) + AdamW (lr 3e-3, betas 0.9/0.95) for the
tied embedding and 1D RMSNorm gains; schedule → warmup 4% → stable →
linear decay-to-0 over final 20%; grad clip 1.0; weight decay 0.1 (Muon
side only); final checkpoint = mean of the model's weights over the last
15% of steps (301 steps here) rather than the raw last-step weights.
Same tokenizer/architecture/batch(8)/block(128) as Run 2.
**Result:** dev bpb **2.0118 → 1.8376** (−8.7% relative), n_params
1,896,160, steps 2,000. Loss curve shows the expected WSD signature:
flat-ish plateau (~3.51 around step 1600-1700) then a sharp drop during
the decay window (3.51 → 3.24 over the last ~300 steps).
**Timing:** ~290-300 ms/step steady state — noticeably slower than
Run 2's plain-AdamW 200-215 ms/step. The Newton-Schulz iteration is a
fixed per-matrix cost (5 iterations of matmuls on each 2D weight,
independent of batch/block size), so it's a flat tax rather than one
that scales with tokens/step — meaning a bigger batch/block (next run)
is nearly free to add on top.
**Conclusion:** the single biggest jump of any run so far, and it
bundles three changes (optimizer, schedule, averaging) that are hard to
cheaply separate at the full 2,000-step budget within the remaining time
box; treated as one lever here, consistent with how the research report
grouped them (all three only pay off *because* steps are capped). Cumulative:
baseline 2.3718 → 1.8376 (**−22.5% relative** after Runs 1-3 combined).

---

## Run 4 — bigger batch×block (data coverage: 0.79 → 1.57 epochs)

**Hypothesis:** from the handout autopsy (Run 0), the starter's own
defaults only show the model ~0.28-0.79 epochs of the 7.3M-byte corpus
in 2,000 steps — free capacity is being left on the table simply by not
looking at enough data, independent of any architecture/optimizer change.
**Change:** block 128 → 256, same batch (8) → tokens/step 1,024 → 2,048
(0.79 → 1.57 epochs over the BPE-tokenized corpus). Everything else
identical to Run 3 (tokenizer, architecture, Muon+AdamW, WSD, clip,
15%-tail averaging).
**Result:** dev bpb **1.8376 → 1.7305** (−5.8% relative), n_params
unchanged (block_size isn't a parameter under RoPE), steps 2,000.
**Timing:** 971 s vs Run 3's 578 s (~1.7x wall-clock) — attention cost
scales with block² and MLP cost scales linearly with tokens/step, so
this lever isn't free the way Muon's fixed per-matrix cost was. Loss was
still monotonically decreasing through step 2000 (2000-loss 2.9452,
lowest of any run) with no sign of overfitting yet at 1.57 epochs.
**Conclusion:** confirms the data-starvation hypothesis; the model
hasn't saturated on this corpus size yet, so more epochs still help.
Given the real (non-free) wall-clock cost of this lever, remaining
exploratory ablations (vocab size, depth/width shape, averaging on/off,
one ambitious probe) will run at a **reduced step budget (~600 steps,
proportionally-scaled schedule)** for fast comparative signal, per the
original research-report plan; only the winning final config gets a
full 2,000-step run for the submitted checkpoint.
Cumulative: baseline 2.3718 → 1.7305 (**−27.0% relative**).

---

## Run 5 — vocab-size sweep (2,048 vs 4,096 vs 8,192), 600-step probes

**Hypothesis:** bigger BPE vocab compresses more bytes/token, but at a
fixed ≤2M-param budget a bigger vocab either eats into model
width/depth (the "vocab tax") or leaves rare merges under-trained on
only 7.3MB — so there should be a sweet spot, not "bigger is better".
**Change:** trained two more BPE variants on `train_corpus.txt` (2,048
and 8,192), measured their compression, then ran three matched 600-step
probes (block 256, batch 8, Muon+WSD+clip+avg — same as Run 4's winning
recipe) differing only in tokenizer/vocab:
  - vocab 2,048 (1,792 merges): 2.355 bytes/token on the 238KB sample;
    n_embd 160/4L fits at 1,568,480 params.
  - vocab 4,096 (current default): 2.809 bytes/token; 1,896,160 params.
  - vocab 8,192 (7,936 merges): 2.898 bytes/token — only **+3.2%** more
    compression than 4,096 for **2x** the vocab (diminishing returns, as
    predicted). Untied+this vocab would blow the param cap outright at
    d=160; even *tied* it needs n_embd trimmed to 128 to fit under 2M
    (1,840,512 params) — a real width tax paid for that extra 3%.
**Result (dev bpb @ 600 steps, lower better):**
  - vocab 2,048 → **1.9386** (1,568,480 params)
  - vocab 4,096 → **1.9268** (1,896,160 params) — **winner**
  - vocab 8,192 @ d=128 → **1.9335** (1,840,512 params)
**Conclusion:** 4,096 wins narrowly over both neighbors (~0.5-0.6%
better), confirming the predicted sweet spot: 2,048 undercompresses
Devanagari relative to 4,096; 8,192's extra compression doesn't
outweigh the width it has to give up (or the under-training of its
rarer merges on 7.3MB) to stay under the param cap. Keeping vocab 4,096
(`bpe_merges.json`, already the default) for the final config.

---

## Final — submitted checkpoint

**Decision:** a depth/width capacity-shape sweep (7L/128d deep vs
2L/208d wide vs current 4L/160d) was started as a 600-step probe but
stopped early to move straight to a final answer rather than continue
open-ended tuning. Rather than spend another ~16 minutes re-running the
full 2,000-step budget on the already-identified winning recipe, **Run
4's checkpoint (`ckpt_ablate4_bigbatch.pt`) is promoted directly to
`ckpt.pt`** — it already used every lever confirmed to help (BPE vocab
4,096 + tied embeddings, RoPE/RMSNorm/SwiGLU/QK-norm/zero-init
architecture, Muon+AdamW hybrid optimizer, WSD schedule, grad clip 1.0,
tail weight averaging, batch 8 × block 256) trained for the full,
legal 2,000 steps.
**Verification:** `python evaluate.py --checkpoint ckpt.pt --text_file dev_eval.txt`
reproduces **{"bpb": 1.7305, "n_params": 1896160, "steps": 2000}** —
under the 2,000,000-param cap, at the 2,000-step cap, interface
unmodified.
**Final result: dev bpb 2.3718 (baseline) → 1.7305 (submitted) = −27.0%
relative reduction**, from five isolated levers (tokenizer, architecture,
optimizer+schedule+averaging, data coverage, vocab-size confirmation),
each measured before being kept.
**What was left unexplored** (would be the next things to try with more
time): the depth/width capacity-shape sweep (started, not concluded),
an explicit weight-averaging on/off ablation (averaging was bundled
into Run 3 rather than isolated), and one deliberately-ambitious probe
expected to lose (e.g. a small MoE, or removing QK-norm to demonstrate
the instability it prevents) — the research report (`RESEARCH_REPORT.md`
§7) predicts both would underperform this dense recipe under the
parameter/step caps, but that prediction was not empirically verified
within the session's time budget.

