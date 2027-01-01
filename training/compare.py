"""Head-to-head on locked test images: our student against the OpenFake authors' detector.

Both get the same whole image, degraded the same way, then apply their own preprocessing.

    python compare.py --manifest m.parquet --split test --detector openfake --out res/openfake_test.json
    python compare.py --manifest m.parquet --split test --detector student.pt --out res/ours_test.json
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

import augment
from train import SIZE, crop_grid, device_setup, load_ckpt, load_rows, per_style, read_rgb

CONDITIONS = ("screen", "web", *augment.EDITS, "recapture")
DISPLAY_SHORT = 768  # short side of a large image on a laptop screen


def shown(img, condition, seed):
    """The image as it appears on a screen after an edit, a recompression or a re-photograph."""
    r = np.random.default_rng(seed)
    h, w = img.shape[:2]
    f = min(1.0, DISPLAY_SHORT / min(h, w))
    img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    if condition == "web":
        return augment.encode(img, ".jpg", r.uniform(60, 90))
    if condition == "recapture":
        return augment.recapture(img, r)
    if condition in augment.EDITS:
        return augment.encode(augment.EDITS[condition](img, r), ".jpg", 85)
    return img


class Shown(Dataset):
    def __init__(self, rows, condition, prepare):
        self.rows, self.condition, self.prepare = rows, condition, prepare

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = self.prepare(shown(read_rgb(self.rows[i]["path"]), self.condition, [11, i]))
        return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2)


class OpenFake:
    """SwinV2-base from the OpenFake demo: whole image squeezed to 256x256, temperature 2."""

    def __init__(self, folder, dev):
        from transformers import AutoModelForImageClassification
        self.net = AutoModelForImageClassification.from_pretrained(folder).to(dev).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @staticmethod
    def prepare(img):
        from PIL import Image
        return np.asarray(Image.fromarray(img).resize((256, 256), Image.BICUBIC))[None]

    def __call__(self, x):
        z = self.net(pixel_values=(x - self.mean) / self.std).logits / 2.0
        return z[:, 1] - z[:, 0]


class Ours:
    def __init__(self, ckpt, dev):
        self.net, c = load_ckpt(ckpt, dev)
        self.temperature, self.max_short = c["temperature"], c["max_short"]

    def prepare(self, img):
        h, w = img.shape[:2]
        f = max(SIZE / min(h, w), min(1.0, self.max_short / min(h, w)))
        if f != 1:
            w, h = max(SIZE, round(w * f)), max(SIZE, round(h * f))
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
        return np.stack([img[y:y + SIZE, x:x + SIZE] for y, x in crop_grid(h, w)])

    def __call__(self, x):
        return self.net(x)[0] / self.temperature


MAYBE_SEEN = {"gpt-image-1.5"}  # training has GPT pictures whose version is not stated


def metrics(y, z):
    hit = (z > 0) == y
    rng = np.random.default_rng(0)
    pos, neg = hit[y == 1], hit[y == 0]
    boot = [(rng.choice(pos, len(pos)).mean() + rng.choice(neg, len(neg)).mean()) / 2 for _ in range(1000)]
    return {"bal_acc": float((pos.mean() + neg.mean()) / 2),
            "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
            "ai_caught": float(pos.mean()), "real_passed": float(neg.mean()),
            "auc": float(roc_auc_score(y, z)),
            "ai_caught_at_1pct_false_alarms": float((z[y == 1] > np.quantile(z[y == 0], 0.99)).mean()) if len(neg)
            else float("nan")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", action="append", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--detector", required=True, help="'openfake' or a student checkpoint")
    ap.add_argument("--baseline-dir", default="../data/baseline")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--per-source", type=int, help="use at most this many images per source")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev, amp = device_setup()
    rows, _ = load_rows(args.manifest, args.split)
    if args.per_source:
        seen, order = {}, np.random.default_rng(0).permutation(len(rows))
        rows = [r for r in (rows[i] for i in order)
                if (k := seen.setdefault((r["label"], r["source"]), [0])) and (k.__setitem__(0, k[0] + 1) or
                                                                              k[0] <= args.per_source)]
    det = OpenFake(args.baseline_dir, dev) if args.detector == "openfake" else Ours(args.detector, dev)
    y = np.array([r["label"] for r in rows])
    src = np.array([r["source"] for r in rows])
    known = {r["source"] for r in load_rows(args.manifest, "train")[0] if r["label"] == 1} | MAYBE_SEEN
    new = np.array([r["label"] == 1 and r["source"] not in known for r in rows])  # generators never trained on
    result = {"detector": args.detector, "split": args.split, "n_ai": int(y.sum()), "n_real": int((1 - y).sum())}
    for cond in args.conditions:
        t, z = time.time(), []
        with torch.inference_mode(), amp:
            for xs in DataLoader(Shown(rows, cond, det.prepare), args.batch, num_workers=args.workers,
                                 collate_fn=list):
                out = det(torch.cat(xs).to(dev).float() / 255).float().cpu()
                z += [p.mean().item() for p in out.split([len(x) for x in xs])]
        z = np.array(z)
        result[cond] = metrics(y, z)
        if 0 < new.sum() < y.sum():
            result[cond]["never_seen"] = {"generators": sorted(set(src[new])), **metrics(y[new | (y == 0)], z[new | (y == 0)])}
            result[cond]["seen"] = metrics(y[~new], z[~new])
        result[cond]["per_style"] = per_style(rows, y, (z > 0) == y)
        result[cond]["per_source_acc"] = {s: float(((z > 0) == y)[src == s].mean()) for s in np.unique(src)}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
        m = result[cond]
        print(f"{cond:12s} bal_acc {m['bal_acc']:.4f} [{m['ci95'][0]:.3f}-{m['ci95'][1]:.3f}] "
              f"AI caught {m['ai_caught']:.3f} real passed {m['real_passed']:.3f} auc {m['auc']:.4f} "
              f"({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
