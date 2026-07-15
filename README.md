# Tiny GPT — 2,000-step / 2M-param CPU language-model speedrun

A from-scratch, pure-PyTorch byte/subword language model for a Hindi+English
corpus, trained under two hard constraints:

- **≤ 2,000 optimizer steps** in the run that produces the checkpoint
- **≤ 2,000,000 total parameters**
- training text: the provided `train_corpus.txt` only — no pretrained weights,
  no external data

The submitted checkpoint scores **1.7305 bits/byte** on the dev set, down from
the **2.3718 bpb** starter baseline (**−27.0%**).

## Results

| Config | Dev bpb | Δ vs baseline |
|---|---|---|
| Baseline starter (byte vocab, LayerNorm, Adam, ~0.28 epochs) | 2.3718 | — |
| + byte-level BPE tokenizer (vocab 4,096) | ~2.12 | −10.5% |
| + Muon + WSD schedule + tail weight-averaging | — | −8.7% |
| + larger batch×block (~1.6 epochs of data) | — | −5.8% |
| **Final submitted checkpoint** | **1.7305** | **−27.0%** |

Full per-run ablations, hypotheses, and timings are in [`RUNLOG.md`](RUNLOG.md);
the one-paragraph rationale is in [`NOTES.md`](NOTES.md).

## Quick start

Train (produces `ckpt.pt`, ~1.5–3 min on a laptop CPU):

```bash
python train.py --data train_corpus.txt --steps 2000 --out ckpt.pt
```

Evaluate (this exact command is what the hidden grader runs):

```bash
python evaluate.py --checkpoint ckpt.pt --text_file dev_eval.txt
```

Evaluation prints one JSON line, e.g.:

```json
{"bpb": 1.7305, "n_params": 1896160, "steps": 2000, "tokens_in_eval": ..., "tokens_scored": ...}
```

`bpb` (bits per byte) is the score — **lower is better**. It is measured per
*byte* of the original text, not per token, so the number is comparable across
submissions regardless of tokenizer choice.

## What's in the box

| File | Purpose |
|---|---|
| `model.py` | The GPT: tied embeddings, RoPE, pre-RMSNorm, SwiGLU MLP, QK-norm, zero-init residual projections (1,896,160 params). |
| `train.py` | Trainer: Muon (2D matrices) + AdamW (embeddings/norms), warmup→stable→decay LR schedule, grad clipping, tail-of-run weight averaging. Enforces the step/param caps. |
| `tokenizer.py` | Byte-level BPE (vocab 4,096) trained only on `train_corpus.txt`; guaranteed lossless with a 256-value byte fallback for any UTF-8 text. |
| `evaluate.py` | Sliding-window bits-per-byte scorer with 50% context carry-over. **Interface is fixed** — keep it working. |
| `ckpt.pt` | The submitted checkpoint (weight-averaged over the final steps). |
| `bpe_merges.json` | Trained BPE merges loaded by the tokenizer. |
| `train_corpus.txt` / `dev_eval.txt` | Training corpus and dev eval text. |
| `RUNLOG.md`, `NOTES.md`, `SUMMARY.html` | Ablation log, summary, and write-up. |

## Design in one breath

The corpus is ~33% Devanagari **by byte volume**, and byte-level tokenization
charges 3 tokens per Hindi character — so the single biggest win was a trained
BPE tokenizer that stops wasting model capacity on byte reassembly. Under a
hard 2,000-step cap, convergence-per-step is the scarcest resource, so the
optimizer (Muon + WSD + weight averaging) matters more than usual; and the
starter's defaults only showed the model ~0.28 epochs, so simply feeding it
more data per step (larger batch×block) bought real gains. Embeddings are tied
because at vocab 4,096 untied embeddings alone would blow the 2M-param cap.

## Constraints (checked at grading)

- max 2,000 optimizer steps in the checkpoint-producing run
- max 2,000,000 total parameters
- training text: `train_corpus.txt` only
- pure PyTorch / NumPy / stdlib; no pretrained anything

`train.py` asserts the step and parameter caps at startup, and `evaluate.py`
verifies the tokenizer round-trips losslessly before scoring.

## Reproducing the tokenizer

The merges ship in `bpe_merges.json`, but you can retrain them:

```bash
python tokenizer.py --data train_corpus.txt --vocab_size 4096
```
