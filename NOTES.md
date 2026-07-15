# NOTES

Best config: byte-level BPE tokenizer (vocab 4,096, trained only on
`train_corpus.txt`, byte-fallback lossless) feeding a 4-layer, d=160,
tied-embedding GPT with RoPE, pre-RMSNorm, SwiGLU, QK-norm, and
zero-initialized residual projections (1,896,160 params) — trained for
the full 2,000 steps with Muon (orthogonalized momentum, 2D matrices
only) + AdamW (embeddings/norms), a warmup→stable→decay-to-zero
schedule, gradient clipping, and tail-of-run weight averaging, at
batch 8 × block 256 (~1.6 epochs of the BPE-tokenized corpus). Dev bpb:
2.3718 (baseline) → 1.7305 (−27.0%). It works because the corpus is a
third Devanagari bytes by volume, and byte-level tokenization was
tripling the token cost of every Hindi character — BPE alone recovered
most of the gain (−10.5%), before any architecture or optimizer change.
Muon+WSD+averaging was the single largest jump (−8.7%), because
convergence-per-step is the scarcest resource under a hard 2,000-step
cap, and the baseline's own defaults only showed the model ~0.28 epochs
of data, so simply raising batch×block bought a further, real
improvement (−5.8%) once the optimizer's extra per-step cost was paid
for. A small vocab-size sweep (2,048 / 4,096 / 8,192) confirmed 4,096 as
the sweet spot — bigger vocab's extra compression didn't outweigh the
parameter budget it costs at this scale. Tying the embeddings was not
optional: at vocab 4,096, untied embeddings alone exceed the
2,000,000-parameter cap.
