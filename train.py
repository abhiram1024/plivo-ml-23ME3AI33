"""Trainer for the 2,000-step / 2,000,000-param speedrun.

Upgrades over the mediocre starter (see RUNLOG.md for the ablations that
justified each one):
  - Muon (orthogonalized SGD-momentum via Newton-Schulz) for the 2D
    hidden matrices, AdamW for the tied embedding/head and 1D norm gains
  - warmup -> stable -> decay-to-zero (WSD) LR schedule
  - gradient clipping
  - batch*block sized toward ~1 epoch of the BPE-tokenized corpus
    (the baseline only sees ~0.28 epochs -- see RESEARCH_REPORT.md #0.5)
  - tail-of-training weight averaging, saved as the final checkpoint

    python train.py --data train_corpus.txt --steps 2000 --out ckpt.pt

HARD CAPS (checked at grading, violations = disqualified run):
  * max 2,000 optimizer steps in the run that produces your checkpoint
  * max 2,000,000 total parameters
  * training text: the provided train_corpus.txt only
  * pure PyTorch / numpy / stdlib; no pretrained anything
"""
import argparse
import time

import torch

from model import GPT, Config
import tokenizer as tokenizer_mod

MAX_STEPS = 2000
MAX_PARAMS = 2_000_000


def get_batch(ids, block, batch, device):
    ix = torch.randint(len(ids) - block - 1, (batch,))
    x = torch.stack([ids[i:i + block] for i in ix])
    y = torch.stack([ids[i + 1:i + 1 + block] for i in ix])
    return x.to(device), y.to(device)


def zeropower_via_newtonschulz5(G, steps=5):
    """Orthogonalize a 2D matrix via quintic Newton-Schulz iteration.
    Pure tensor ops (matmuls) -- no custom kernel."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    X = X / (X.norm() + 1e-7)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """Momentum-orthogonalized SGD for 2D parameter matrices."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True,
                 ns_steps=5, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                         ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0:
                    p.mul_(1 - lr * wd)
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(mom).add_(g)
                g = g.add(buf, alpha=mom) if group["nesterov"] else buf
                u = zeropower_via_newtonschulz5(g, steps=group["ns_steps"])
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(u, alpha=-lr * scale)


def wsd_multiplier(step, total_steps, warmup_frac=0.04, decay_frac=0.2):
    """Warmup -> stable plateau -> linear decay to 0. Returns a [0,1]
    multiplier on the peak LR."""
    warmup = max(1, int(total_steps * warmup_frac))
    decay = max(1, int(total_steps * decay_frac))
    stable_end = total_steps - decay
    if step < warmup:
        return step / warmup
    if step < stable_end:
        return 1.0
    t = (step - stable_end) / decay
    return max(0.0, 1.0 - t)


def build_optimizers(model, muon_lr, adam_lr, weight_decay):
    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        if p.ndim == 2 and "tok_emb" not in name and "head" not in name:
            muon_params.append(p)
        else:
            adam_params.append(p)
    muon = Muon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=weight_decay)
    adamw = torch.optim.AdamW(adam_params, lr=adam_lr, betas=(0.9, 0.95),
                               weight_decay=0.0, eps=1e-8)
    return muon, adamw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--muon_lr", type=float, default=0.02)
    ap.add_argument("--adam_lr", type=float, default=3e-3)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--warmup_frac", type=float, default=0.04)
    ap.add_argument("--decay_frac", type=float, default=0.2)
    ap.add_argument("--avg_frac", type=float, default=0.15,
                     help="fraction of tail steps to weight-average into ckpt")
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=160)
    ap.add_argument("--mlp_kind", default="swiglu", choices=["swiglu", "relu2"])
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="ckpt.pt")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--optimizer", default="muon", choices=["muon", "adamw"],
                     help="'adamw' = single AdamW for all params (ablation baseline)")
    ap.add_argument("--schedule", default="wsd", choices=["wsd", "constant"],
                     help="'constant' = no warmup/decay, flat lr (ablation baseline)")
    ap.add_argument("--tokenizer_merges", default=None,
                     help="override path to a bpe_merges.json variant (for vocab-size ablations)")
    args = ap.parse_args()
    assert args.steps <= MAX_STEPS, f"cap: max {MAX_STEPS} steps"
    torch.manual_seed(args.seed)
    device = "cpu"

    text = open(args.data, encoding="utf-8").read()
    tok = tokenizer_mod.load(args.tokenizer_merges)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    print(f"corpus: {len(text.encode('utf-8')):,} bytes -> {len(ids):,} tokens "
          f"(vocab {tok.vocab_size})")
    tokens_per_step = args.batch * args.block
    print(f"tokens/step {tokens_per_step:,}  total tokens {tokens_per_step*args.steps:,}"
          f"  ({tokens_per_step*args.steps/len(ids):.2f} epochs)")

    cfg = Config()
    cfg.vocab_size = tok.vocab_size
    cfg.block_size = args.block
    cfg.n_layer = args.n_layer
    cfg.n_head = args.n_head
    cfg.n_embd = args.n_embd
    cfg.mlp_kind = args.mlp_kind
    cfg.dropout = args.dropout
    cfg.tie_weights = True
    model = GPT(cfg).to(device)
    n = model.n_params()
    print(f"model: {n:,} params")
    assert n <= MAX_PARAMS, f"cap: max {MAX_PARAMS:,} params"

    if args.optimizer == "muon":
        muon, adamw = build_optimizers(model, args.muon_lr, args.adam_lr,
                                        args.weight_decay)
        optimizers = [muon, adamw]
        peak_lrs = [args.muon_lr, args.adam_lr]
    else:
        adamw = torch.optim.AdamW(model.parameters(), lr=args.adam_lr,
                                   betas=(0.9, 0.95), weight_decay=args.weight_decay)
        optimizers = [adamw]
        peak_lrs = [args.adam_lr]

    avg_start = int(args.steps * (1 - args.avg_frac))
    avg_state = None
    avg_count = 0

    model.train()
    t0 = time.time()
    losses = []
    for step in range(1, args.steps + 1):
        mult = (wsd_multiplier(step, args.steps, args.warmup_frac, args.decay_frac)
                if args.schedule == "wsd" else 1.0)
        for opt, peak in zip(optimizers, peak_lrs):
            for g in opt.param_groups:
                g["lr"] = peak * mult

        x, y = get_batch(ids, cfg.block_size, args.batch, device)
        _, loss = model(x, y)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        for opt in optimizers:
            opt.step()
        losses.append(loss.item())

        if step >= avg_start:
            sd = model.state_dict()
            if avg_state is None:
                avg_state = {k: v.detach().clone().float() for k, v in sd.items()}
            else:
                for k, v in sd.items():
                    avg_state[k].add_(v.float())
            avg_count += 1

        if step % args.log_every == 0 or step == 1:
            avg = sum(losses[-args.log_every:]) / len(losses[-args.log_every:])
            print(f"step {step:5d}  loss {avg:.4f}  lr_mult {mult:.3f}  "
                  f"({(time.time()-t0)/step*1000:.0f} ms/step)")

    if avg_state is not None and avg_count > 0:
        for k in avg_state:
            avg_state[k].div_(avg_count)
        final_state = {k: v.to(model.state_dict()[k].dtype)
                        for k, v in avg_state.items()}
    else:
        final_state = model.state_dict()

    torch.save({"model": final_state,
                "config": {k: getattr(cfg, k) for k in dir(cfg)
                           if not k.startswith("_")
                           and not callable(getattr(cfg, k))},
                "steps": args.steps,
                "train_loss_curve": losses}, args.out)
    print(f"saved {args.out}  ({time.time()-t0:.0f}s total)"
          f"  (averaged last {avg_count} steps)" if avg_count else "")


if __name__ == "__main__":
    main()
