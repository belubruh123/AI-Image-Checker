"""Set the decision threshold and the confidence of a finished student on development images.

Training balances the classes crop by crop, but the app judges whole pictures from several views. A scale and
an offset, fitted on whole pictures of both kinds in equal weight, put the 50% mark where it belongs and make
the percentages honest. They go into the last layer, so nothing else has to know about them.

The fit leaves out dev_ood, the generators that training never saw. With those in it, the mark moves until more
of them are caught, and real pictures pay for it: 90% instead of 94% of them pass when photographed from a
screen. Locked splits are refused.

    python calibrate.py --manifest m.parquet --ckpt post.pt --out final.pt
    python calibrate.py --ckpt post.pt --out final.pt --set 2.32 -0.09     # with known numbers
"""
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from clean import LOCKED
from compare import Ours, Shown, metrics
from train import device_setup, load_rows


def fit(z, y):
    """Scale and offset with the lowest log loss when real and AI count the same."""
    z, t = torch.tensor(z, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    w = torch.where(t == 1, 0.5 / t.sum(), 0.5 / (1 - t).sum())
    log_scale, offset = (torch.zeros((), dtype=torch.float64, requires_grad=True) for _ in range(2))
    opt = torch.optim.LBFGS([log_scale, offset], max_iter=200, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        out = (w * torch.nn.functional.binary_cross_entropy_with_logits(
            z * log_scale.exp() + offset, t, reduction="none")).sum()
        out.backward()
        return out

    opt.step(loss)
    return log_scale.exp().item(), offset.item()


def save(ckpt, out, scale, offset):
    """Build scale and offset into the last layer. They apply to the calibrated logit, after the temperature."""
    c = torch.load(ckpt, map_location="cpu", weights_only=True)
    weight = scale / c["temperature"]
    c["state"]["head.weight"] = c["state"]["head.weight"] * weight
    c["state"]["head.bias"] = c["state"]["head.bias"] * weight + offset
    torch.save({**c, "temperature": 1.0}, out)
    print(f"scale {scale:.3f}, offset {offset:+.3f}, saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", action="append")
    ap.add_argument("--split", default="val")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", nargs="+", default=["screen", "web", "recapture"])
    ap.add_argument("--limit", type=int, help="use at most this many pictures")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--set", nargs=2, type=float, metavar=("SCALE", "OFFSET"), help="use these instead of a fit")
    args = ap.parse_args()
    if args.set:
        return save(args.ckpt, args.out, *args.set)
    if set(args.split.split("+")) & (set(LOCKED) - {"dev_ood"}):
        raise SystemExit("locked images are for the final test only")
    dev, amp = device_setup()
    rows, _ = load_rows(args.manifest, args.split)
    rows = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))[:args.limit]]
    det, y, z = Ours(args.ckpt, dev), np.array([r["label"] for r in rows]), []
    for cond in args.conditions:
        out = []
        with torch.inference_mode(), amp:
            for xs in DataLoader(Shown(rows, cond, det.prepare), 16, num_workers=args.workers, collate_fn=list):
                got = det(torch.cat(xs).to(dev).float() / 255).float().cpu()
                out += [p.mean().item() for p in got.split([len(x) for x in xs])]
        z.append(out)
    z = np.array(z)  # (conditions, pictures)
    fold = np.arange(len(rows)) % 5  # scores below come from a fit that did not see the picture
    after = np.zeros_like(z)
    for k in range(5):
        scale, offset = fit(z[:, fold != k].ravel(), np.tile(y[fold != k], len(z)))
        after[:, fold == k] = z[:, fold == k] * scale + offset
    for cond, a, b in zip(args.conditions, z, after):
        for name, v in (("before", a), ("after", b)):
            m = metrics(y, v)
            print(f"{cond:12s} {name:6s} bal_acc {m['bal_acc']:.4f} [{m['ci95'][0]:.3f}-{m['ci95'][1]:.3f}] "
                  f"AI caught {m['ai_caught']:.3f} real passed {m['real_passed']:.3f}", flush=True)
    scale, offset = fit(z.ravel(), np.tile(y, len(z)))
    print(f"from {len(rows)} pictures:")
    save(args.ckpt, args.out, scale, offset)


if __name__ == "__main__":
    main()
