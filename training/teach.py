"""Record what a strong, slow detector sees in every training image, for distillation.

One pass over the training split with the OpenFake authors' detector (SwinV2-B, whole image at 256 px, the
input it was made for). Saves its logit and its features. `train.py student --targets` then teaches the small
network to predict both from any crop, and ignores the recorded answer wherever it disagrees with the label.

    python teach.py --manifest m.parquet --out targets
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from compare import OpenFake, shown
from train import device_setup, load_rows, read_rgb


class Recorder(OpenFake):
    """Returns the features as well. (8-bit layers were tried: 1.3x faster, but they distort the features.)"""

    def __init__(self, folder, dev):
        super().__init__(folder, dev)
        self.net.classifier.register_forward_pre_hook(lambda _, x: setattr(self, "feat", x[0]))

    def __call__(self, x):
        return super().__call__(x), self.feat


class Whole(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = OpenFake.prepare(shown(read_rgb(self.rows[i]["path"]), "web", [13, i]))[0]
        return torch.from_numpy(x.copy()).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", action="append", required=True)
    ap.add_argument("--baseline-dir", default="../data/baseline")
    ap.add_argument("--out", required=True, help="folder; an interrupted run continues where it stopped")
    ap.add_argument("--part", type=int, default=1024, help="images per saved file")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    dev, amp = device_setup()
    rows, _ = load_rows(args.manifest, "train")
    # A fixed shuffle, so an unfinished recording is still a fair sample of the training set.
    rows = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    teacher = Recorder(args.baseline_dir, dev)
    for at in range(0, len(rows), args.part):
        file, part, start = out / f"{at:06d}.npz", rows[at:at + args.part], time.time()
        if file.exists():
            continue
        logit, feat = [], []
        with torch.inference_mode(), amp:
            for x in DataLoader(Whole(part), 16, num_workers=args.workers):
                z, f = teacher(x.to(dev).float() / 255)
                logit.append(z.float().cpu())
                feat.append(f.float().cpu())
        z, y = torch.cat(logit).numpy(), np.array([r["label"] for r in part])
        tmp = file.with_suffix(".tmp.npz")
        np.savez(tmp, path=np.array([r["path"] for r in part]), logit=z,
                 feat=torch.cat(feat).numpy().astype(np.float16))
        tmp.rename(file)
        print(f"{at + len(part)}/{len(rows)} images, agrees with the label on {((z > 0) == y).mean():.1%}, "
              f"{len(part) / (time.time() - start):.1f} img/s", flush=True)


if __name__ == "__main__":
    main()
