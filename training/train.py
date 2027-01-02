"""Train the teacher, distil the student, evaluate per condition and generator, export ONNX.

    python train.py teacher --manifest m.parquet --out teacher.pt
    python train.py student --manifest m.parquet --teacher teacher.pt --out student.pt
    python train.py student --manifest m.parquet --targets targets --out student.pt   (see teach.py)
    python train.py mine    --manifest m.parquet --ckpt student.pt --out hard.parquet
    python train.py student --manifest m.parquet --init student.pt --hard hard.parquet --lr 1e-4 --out post.pt
    python train.py eval    --manifest m.parquet --ckpt student.pt [--split test]
    python train.py export  --ckpt student.pt --out ../app/model.onnx
"""
import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, Sampler

import augment
from models import Exported, Student, Teacher, consistency_loss, distill_loss

SIZE = 224
LARGE = 768  # the app shrinks bigger pictures to this short side
CONDITIONS = ("screen", "web", "large", "edited", "recapture")  # checked during training
EVAL_CONDITIONS = ("screen", "web", "large", *augment.EDITS, "edited", "recapture")


def load_rows(paths, split, holdout=()):
    rows = [r for p in paths for r in pq.read_table(p).to_pylist()]
    if len(paths) == 1:  # packed pictures are listed relative to the manifest
        for r in rows:
            r["path"] = str(Path(paths[0]).parent / r["path"]) if ":" in r["path"] else r["path"]
    short = {lab: [min(r["w"], r["h"]) for r in rows if r["label"] == lab] for lab in (0, 1)}
    if not short[0] or not short[1]:
        raise SystemExit("the manifests must contain both real and AI images")
    # Evaluation size that nearly all images of both classes reach, so that size is no cue there.
    max_short = int(min(LARGE, *(np.percentile(v, 10) for v in short.values())))
    if split == "train":
        rows = [r for r in rows if r["split"] == "train" and r["source"] not in holdout]
    else:
        # Held-out generators are never trained on, so all their images can be tested.
        wanted = split.split("+")
        picked = [r for r in rows if r["split"] in wanted or r["source"] in holdout]
        for lab in {0, 1} - {r["label"] for r in picked}:  # a split with one class borrows the other
            picked += [r for r in rows if r["split"] == "val" and r["label"] == lab]
        rows = picked
    return rows, max_short


def read_rgb(path):
    """Read a picture file, or one inside a packed file, written "file:offset:size"."""
    file, *span = path.rsplit(":", 2)
    if len(span) == 2:
        with open(file, "rb") as f:
            f.seek(int(span[0]))
            img = cv2.imdecode(np.frombuffer(f.read(int(span[1])), np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read {path}")
    return augment.swap(img)


def eval_view(img, r, condition, max_short):
    h, w = img.shape[:2]
    f = min(1.0, max_short / min(h, w))
    img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    if condition in ("web", "large"):
        img = augment.encode(img, ".jpg", r.uniform(60, 90))
    elif condition != "screen":
        img = augment.crop(img, int(SIZE * 1.1))
        if condition == "recapture":
            img = augment.recapture(img, r)
        elif condition == "edited":
            img = augment.degrade(img, r, p_recapture=0)
        else:
            img = augment.encode(augment.EDITS[condition](img, r), ".jpg", 85)
    return augment.crop(img, SIZE).copy()


def crop_grid(h, w, size=SIZE, most=5):
    """Crop corners covering an h x w region."""
    if min(h, w) >= 1.5 * size:
        return [((h - size) // 2, (w - size) // 2), (0, 0), (0, w - size), (h - size, 0), (h - size, w - size)]
    n = min(most, max(1, round(max(h, w) / size)))
    at = [i / (n - 1) if n > 1 else 0.5 for i in range(n)]
    return [(int((h - size) * (a if h > w else 0.5)), int((w - size) * (a if w >= h else 0.5))) for a in at]


def views(img):
    """What the app judges a picture by: crops at its real size, and the whole picture made smaller.

    The crops show the fine texture, the small views how everything fits together. On development pictures the
    two together are right clearly more often than five crops. Mirrored in app/src/classifier.rs and web/detector.js.
    """
    def crop(x, a, b):
        m = [x.shape[i] - SIZE for i in (0, 1)]
        return x[int(m[0] * a):int(m[0] * a) + SIZE, int(m[1] * b):int(m[1] * b) + SIZE]

    h, w = img.shape[:2]
    if min(h, w) < 1.5 * SIZE:
        return [img[y:y + SIZE, x:x + SIZE] for y, x in crop_grid(h, w)]
    small = []
    for short in (SIZE * 3 // 2, SIZE):
        f = short / min(h, w)
        small.append(img if f == 1 else cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA))
    return [crop(img, .5, .5), crop(small[0], .5, .5), crop(img, 0, 0), crop(img, 1, 1), crop(small[1], .5, .5)]


class ScaledCrops(Dataset):
    """Web-compressed images at a fixed short side, tiled into crops the way the app does it."""

    def __init__(self, rows, short):
        self.rows, self.short = rows, short

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = read_rgb(self.rows[i]["path"])
        h, w = img.shape[:2]
        f = self.short / min(h, w)
        h, w = max(SIZE, round(h * f)), max(SIZE, round(w * f))
        img = augment.encode(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), ".jpg",
                             np.random.default_rng([7, i]).uniform(60, 90))
        crops = np.stack([img[y:y + SIZE, x:x + SIZE] for y, x in crop_grid(h, w)])
        return torch.from_numpy(crops).permute(0, 3, 1, 2)


@torch.inference_mode()
def scale_sweep(model, rows, scales, dev, amp, workers):
    """Accuracy per display size. Images are only ever shrunk, never enlarged to reach a scale."""
    out = {}
    for short in scales:
        use = [r for r in rows if min(r["w"], r["h"]) >= short]
        y = np.array([r["label"] for r in use])
        if len(set(y.tolist())) < 2:
            out[short] = {"n": len(use), "note": "needs both classes at this size"}
            continue
        z = []
        for crops in DataLoader(ScaledCrops(use, short), 16, num_workers=workers, collate_fn=list):
            with amp:
                logit = model(torch.cat(crops).to(dev).float() / 255)[0].float().cpu()
            z += [part.mean().item() for part in logit.split([len(c) for c in crops])]
        z = np.array(z)
        out[short] = {"n": len(use), "auc": float(roc_auc_score(y, z)),
                      "bal_acc": float(balanced_accuracy(y, z))}
    return out


class Targets:
    """What teach.py recorded for each image: a logit and standardised features."""

    def __init__(self, folder):
        parts = [np.load(f) for f in sorted(Path(folder).glob("[0-9]*[0-9].npz"))]
        if not parts:
            raise SystemExit(f"nothing recorded in {folder}")
        self.at = {p: i for i, p in enumerate(np.concatenate([d["path"] for d in parts]).tolist())}
        self.logit = np.concatenate([d["logit"] for d in parts])
        feat = np.concatenate([d["feat"] for d in parts]).astype(np.float32)
        self.feat = ((feat - feat.mean(0)) / (feat.std(0) + 1e-6)).astype(np.float16)
        self.dim = feat.shape[1]

    def of(self, row):
        i = self.at.get(row["path"])
        if i is None:  # a wrong answer, which distill_loss ignores
            return 1.0 - 2.0 * row["label"], np.zeros(self.dim, np.float32)
        return float(self.logit[i]), self.feat[i].astype(np.float32)


class Images(Dataset):
    def __init__(self, rows, max_short, condition=None, seed=0, targets=None):
        self.rows, self.max_short, self.condition, self.seed = rows, max_short, condition, seed
        self.targets = targets

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.condition is None:
            i, short = i  # from ScaleSampler
        row = self.rows[i]
        img = read_rgb(row["path"])
        if self.condition is None:
            r = np.random.default_rng(int(torch.randint(2 ** 62, ()).item()))
            pair = np.stack(augment.train_pair(img, r, SIZE, short))
            taught = self.targets.of(row) if self.targets else ()
            return torch.from_numpy(pair).permute(0, 3, 1, 2), float(row["label"]), *taught
        img = eval_view(img, np.random.default_rng([self.seed, i]), self.condition, self.max_short)
        return torch.from_numpy(img).permute(2, 0, 1), float(row["label"])


class ScaleSampler(Sampler):
    """Draws (image, display size) pairs so that neither the size nor the style says anything about the label.

    The size comes first, then a style, then real or AI with equal odds, then a source, then an image
    that is at least that large. Images are never enlarged, so small ones only appear at small sizes.
    A style is drawn by the square root of how many images its rarer class has, and never when one
    class lacks it. Sources are drawn by the square root of their size: no source dominates, and none
    is repeated endlessly. `hard` maps a path to its loss and favours difficult images inside each
    source, without changing the balance between sources, styles or classes.
    """

    def __init__(self, rows, n, hard=None, seed=0, smallest=int(SIZE * 1.1), largest=1024, enough=20, bins=48):
        self.n, self.seed, self.range, self.bins = n, seed, (np.log(smallest), np.log(largest)), bins
        by = {}
        for i, r in enumerate(rows):
            # Clipped, so a few mislabelled images cannot take over the training.
            weight = 0.2 + min(hard.get(r["path"], 0.0), 2.0) if hard else 1.0
            by.setdefault((r.get("style", ""), r["label"], r["source"]), []).append((-min(r["w"], r["h"]), i, weight))
        sources = []
        for (style, label, _), items in sorted(by.items()):
            short, index, weight = zip(*sorted(items))  # largest first
            sources.append((style, label, np.array(short), np.array(index), np.cumsum(weight)))
        self.table = [self.at_size(sources, np.exp(np.interp(b + 1, (0, bins), self.range)), enough) for b in range(bins)]
        if not any(t[0] for t in self.table):
            raise SystemExit("no style has enough real and AI images")

    @staticmethod
    def at_size(sources, size, enough):
        """The styles that both classes have at this size, as (cumulative odds, {label: (odds, sources)})."""
        cells = {}
        for style, label, short, index, weight in sources:
            k = int(np.searchsorted(short, -size, side="right"))
            if k >= min(enough, len(short)):
                cells.setdefault(style, {0: [], 1: []})[label].append((k, index, weight))
        styles, odds = [], []
        for style, cell in cells.items():
            least = min(sum(k for k, _, _ in cell[lab]) for lab in (0, 1))
            if least >= enough:
                styles.append({lab: (np.cumsum([k ** 0.5 for k, _, _ in cell[lab]]), cell[lab]) for lab in (0, 1)})
                odds.append(least ** 0.5)
        return styles, np.cumsum(odds)

    def __len__(self):
        return self.n

    def __iter__(self):
        r = np.random.default_rng(self.seed)
        left = self.n
        while left:
            at = r.uniform(0, self.bins)
            styles, odds = self.table[int(at)]
            if not styles:
                continue
            style = styles[np.searchsorted(odds, r.uniform(0, odds[-1]), side="right")]
            share, sources = style[int(r.integers(2))]
            k, index, cumulative = sources[np.searchsorted(share, r.uniform(0, share[-1]), side="right")]
            pick = np.searchsorted(cumulative[:k], r.uniform(0, cumulative[k - 1]), side="right")
            yield int(index[min(pick, k - 1)]), float(np.exp(np.interp(at, (0, self.bins), self.range)))
            left -= 1


def device_setup():
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    half = torch.bfloat16
    if dev == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        half = torch.float16  # older cards such as the T4
    return dev, torch.autocast(dev, half, enabled=dev == "cuda")


def save_ckpt(model, args, path, **extra):
    state = model.small_state() if isinstance(model, Teacher) else \
        {k: v for k, v in model.state_dict().items() if not k.startswith("proj.")}
    torch.save({"arch": args.arch, "kind": args.cmd, "state": state, **extra}, path)


def load_ckpt(path, dev, pretrained=True):
    c = torch.load(path, map_location="cpu", weights_only=True)
    model = Teacher(c["arch"], pretrained) if c["kind"] == "teacher" else Student(c["arch"])
    missing, unexpected = model.load_state_dict(c["state"], strict=False)
    bad = [k for k in missing if c["kind"] == "student" or k.startswith("head.") or k.endswith((".a", ".b"))]
    if bad or unexpected:
        raise SystemExit(f"checkpoint mismatch: missing {bad[:3]}, unexpected {unexpected[:3]}")
    return model.to(dev).eval(), c


@torch.inference_mode()
def predict(model, rows, max_short, condition, dev, amp, workers, batch=64):
    dl = DataLoader(Images(rows, max_short, condition), batch, num_workers=workers)
    out = []
    for x, _ in dl:
        with amp:
            x = (x.to(dev).float() / 255).contiguous(memory_format=torch.channels_last)
            out.append(model(x)[0].float().cpu())
    return torch.cat(out).numpy()


def balanced_accuracy(y, logit, threshold=0.0):
    return ((logit[y == 1] > threshold).mean() + (logit[y == 0] <= threshold).mean()) / 2


def per_style(rows, y, hit):
    """Accuracy on real and on AI pictures of each style, where there are enough to tell."""
    style = np.array([r.get("style", "") for r in rows])
    cells = {s: [hit[(style == s) & (y == lab)] for lab in (0, 1)] for s in np.unique(style) if s}
    return {str(s): {"real_passed": float(a.mean()), "ai_caught": float(b.mean()), "n": [len(a), len(b)]}
            for s, (a, b) in cells.items() if min(len(a), len(b)) >= 10}


def report(model, rows, max_short, dev, amp, workers, temperature=1.0, conditions=CONDITIONS):
    """Metrics per condition, plus all labels and logits for calibration."""
    result, labels, logits = {}, [], []
    for cond in conditions:
        use, short = rows, max_short
        if cond == "large":
            use, short = [r for r in rows if min(r["w"], r["h"]) >= LARGE], LARGE
        y = np.array([r["label"] for r in use])
        src = np.array([r["source"] for r in use])
        z = predict(model, use, short, cond, dev, amp, workers)
        labels.append(y)
        logits.append(z)
        p = 1 / (1 + np.exp(-z / temperature))
        conf = np.maximum(p, 1 - p)
        hit = (p > 0.5) == y
        bins = np.minimum((conf * 10).astype(int), 9)
        ece = sum(abs(hit[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
                  for b in np.unique(bins))
        result[cond] = {"auc": float(roc_auc_score(y, z)), "bal_acc": float(balanced_accuracy(y, z)),
                        "ece": float(ece),
                        "per_style": per_style(use, y, hit),
                        "per_source_acc": {s: float(hit[src == s].mean()) for s in np.unique(src)}}
    return result, np.concatenate(labels), np.concatenate(logits)


def fit_temperature(y, z):
    z, t = torch.tensor(z), torch.tensor(y).float()
    grid = np.geomspace(0.25, 8, 120)
    return float(grid[np.argmin([F.binary_cross_entropy_with_logits(z / g, t).item() for g in grid])])


def fit(args):
    dev, amp = device_setup()
    torch.manual_seed(args.seed)
    rows, max_short = load_rows(args.manifest, "train", args.holdout)
    val, _ = load_rows(args.manifest, "val+dev_ood")  # includes generators never trained on
    val = [r for r in val if r["source"] not in args.holdout]
    if args.val_limit and len(val) > args.val_limit:
        val = [val[i] for i in np.random.default_rng(0).permutation(len(val))[:args.val_limit]]
    teacher = targets = None
    if args.cmd == "teacher":
        model = load_ckpt(args.init, "cpu", not args.no_pretrained)[0] if args.init else \
            Teacher(args.arch, not args.no_pretrained)
    else:
        if args.teacher:
            second = "cuda:1" if torch.cuda.device_count() > 1 else dev  # a second GPU carries the teacher
            teacher, _ = load_ckpt(args.teacher, second, not args.no_pretrained)
        elif args.targets:
            targets = Targets(args.targets)
            print(f"recorded teacher answers for {sum(r['path'] in targets.at for r in rows)} of {len(rows)} images")
        dim = (teacher or targets).dim if teacher or targets else 0
        was = torch.load(args.init, map_location="cpu", weights_only=True) if args.init else None
        if was:
            args.arch = was["arch"]
        model = Student(args.arch, not args.no_pretrained and not was, dim)
        if was:
            left = model.load_state_dict(was["state"], strict=False)
            if left.unexpected_keys or any(not k.startswith("proj.") for k in left.missing_keys):
                raise SystemExit(f"{args.init} does not fit {args.arch}")
    model.to(dev)
    if args.cmd == "student":
        model.to(memory_format=torch.channels_last)  # about a third faster on a CPU
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{args.cmd} {args.arch}: {sum(p.numel() for p in params) / 1e6:.2f}M trainable, "
          f"{len(rows)} train / {len(val)} val, max_short {max_short}, {dev}", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda" and amp.fast_dtype == torch.float16)
    run = model
    if args.cmd == "teacher" and torch.cuda.device_count() > 1:
        run = torch.nn.DataParallel(model)
    hard = None
    if getattr(args, "hard", None):
        hard = {r["path"]: r["loss"] for r in pq.read_table(args.hard).to_pylist()}
    ema = copy.deepcopy(model).eval() if args.cmd == "student" else None
    best, start, running, first, bad = -1.0, time.time(), [], 0, 0
    part = Path(args.out + ".part")  # renamed at the end, so an interrupted run never looks finished
    saved = Path(args.out + ".resume")
    judged_on = hashlib.sha256("\n".join(r["path"] for r in val).encode()).hexdigest()
    if args.save_every and saved.exists():
        was = torch.load(saved, map_location=dev, weights_only=True)
        model.load_state_dict(was["model"])
        opt.load_state_dict(was["opt"])
        scaler.load_state_dict(was["scaler"])
        if ema is not None:
            ema.load_state_dict(was["ema"])
        first, start = was["step"], start - was["spent"]
        if was.get("judged_on") == judged_on:  # scores on other validation images do not compare
            best = was["best"]
        print(f"continuing after step {first}, best so far {best:.4f}", flush=True)
        if first >= args.steps:
            raise SystemExit(f"{saved} is already at the last step")
    # A continued run draws other images than the ones it has already seen.
    dl = DataLoader(Images(rows, max_short, targets=targets), args.batch, num_workers=args.workers, drop_last=True,
                    sampler=ScaleSampler(rows, (args.steps - first) * args.batch, hard, args.seed + first),
                    pin_memory=dev == "cuda")

    def remember(step):
        new = Path(f"{saved}.tmp")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict() if ema is not None else None,
                    "opt": opt.state_dict(), "scaler": scaler.state_dict(), "best": best, "step": step, "judged_on": judged_on,
                    "spent": time.time() - start}, new)
        new.replace(saved)

    def validate(step):
        nonlocal best
        target = ema or model
        target.eval()
        res, y, logits = report(target, val, max_short, dev, amp, args.workers)
        score = float(np.mean([res[c]["auc"] for c in CONDITIONS]))
        line = " | ".join(f"{c} auc {res[c]['auc']:.3f} acc {res[c]['bal_acc']:.3f}" for c in CONDITIONS)
        print(f"[val {step}] {line}", flush=True)
        styles = res["web"]["per_style"].items()
        print("    web, real passed / AI caught: " +
              ", ".join(f"{s} {v['real_passed']:.2f}/{v['ai_caught']:.2f}" for s, v in styles), flush=True)
        if score > best:
            best = score
            save_ckpt(target, args, part, temperature=fit_temperature(y, logits),
                      max_short=LARGE, step=step, score=score)

    for step, (x, y, *taught) in enumerate(dl, first + 1):
        # With --hours the schedule follows the clock, so the run always ends properly within a session.
        done = max(step / args.steps, (time.time() - start) / 3600 / args.hours)
        for group in opt.param_groups:
            group["lr"] = args.lr * min(done / 0.05 + 1e-3, 1.0) * 0.5 * (1 + math.cos(math.pi * min(done, 1.0)))
        model.train()
        # (batch, 2 views) -> all untouched crops first, then all edited ones
        x = x.to(dev, non_blocking=True).transpose(0, 1).flatten(0, 1).float() / 255
        x = x.contiguous(memory_format=torch.channels_last)
        y, n = y.to(dev).float().repeat(2), len(y)
        with amp:
            logit, feat = run(x)
            if args.cmd == "teacher":
                loss = F.binary_cross_entropy_with_logits(logit, y * 0.95 + 0.025)
            else:
                t_logit, t_feat = (t.to(dev).float().repeat(2, *[1] * (t.dim() - 1)) for t in taught) \
                    if taught else (None, None)
                if teacher is not None:
                    with torch.no_grad():
                        # The teacher only sees untouched crops; the student must match it on edited ones.
                        t_logit, t_feat = (t.float().to(dev).repeat(2, *[1] * (t.dim() - 1))
                                           for t in teacher(x[:n].to(second)))
                loss = distill_loss(model, logit, feat, y, t_logit, t_feat, args.alpha, args.temp, args.beta)
            loss = loss + args.gamma * consistency_loss(logit, n)
        if not torch.isfinite(loss):  # 16-bit numbers can overflow once in hours; that must not end the run
            bad += 1
            print(f"step {step}: loss {loss.item()}, batch left out", flush=True)
            if bad >= 20:
                raise SystemExit("too many batches in a row without a usable loss")
            with torch.no_grad():  # the overflow may have reached the running averages of batch norm
                for b, e in zip(model.buffers(), ema.buffers() if ema is not None else ()):
                    if b.is_floating_point() and not torch.isfinite(b).all():
                        b.copy_(e)
            continue
        bad = 0
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        if ema is not None:
            d = min(args.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
                    e.lerp_(m, 1 - d) if e.is_floating_point() else e.copy_(m)
        hit = ((logit.detach() > 0) == (y > 0.5)).float()
        running.append((loss.item(), hit[:n].mean().item(), hit[n:].mean().item()))
        if step % args.log_every == 0:
            mean = np.mean(running, axis=0)
            print(f"step {step}/{args.steps} {done:.1%} loss {mean[0]:.4f} acc {mean[1]:.3f} edited {mean[2]:.3f} "
                  f"{step * args.batch / (time.time() - start):.0f} img/s", flush=True)
            running.clear()
        if step % args.val_every == 0 or done >= 1:
            validate(step)
        if done >= 1:
            break
        if time.time() - start >= args.pause_after * 3600:
            validate(step)
            remember(step)
            print(f"paused after step {step}, {done:.0%} of the schedule", flush=True)
            return
        if args.save_every and step % args.save_every == 0:
            remember(step)
    part.replace(args.out)
    saved.unlink(missing_ok=True)
    print(f"best mean val AUC {best:.4f}, saved {args.out}")


def evaluate(args):
    dev, amp = device_setup()
    model, c = load_ckpt(args.ckpt, dev)
    rows, max_short = load_rows(args.manifest, args.split, args.holdout)
    res, _, _ = report(model, rows, max_short, dev, amp, args.workers, c["temperature"],
                       EVAL_CONDITIONS)
    res["by_short_side"] = scale_sweep(model, rows, args.scales, dev, amp, args.workers)
    print(json.dumps(res, indent=2))


def mine(args):
    """Score every training image, untouched and edited, and save its worst loss."""
    dev, amp = device_setup()
    model, c = load_ckpt(args.ckpt, dev)
    rows, max_short = load_rows(args.manifest, "train")
    y = np.array([r["label"] for r in rows])
    loss = np.zeros(len(rows))
    for cond in ("web", "edited"):
        z = predict(model, rows, max_short, cond, dev, amp, args.workers) / c["temperature"]
        loss = np.maximum(loss, np.logaddexp(0, np.where(y == 1, -z, z)))
    pq.write_table(pa.Table.from_pylist([{"path": r["path"], "loss": float(v)} for r, v in zip(rows, loss)]),
                   args.out)
    wrong = loss > np.log(2)
    print(f"{len(rows)} images, wrong in at least one view: {wrong.mean():.1%} "
          f"(real {wrong[y == 0].mean():.1%}, AI {wrong[y == 1].mean():.1%})")


def export(args):
    import onnxruntime as ort
    model, c = load_ckpt(args.ckpt, "cpu")
    wrapped = Exported(model, c["temperature"]).eval()
    x = torch.rand(1, 3, SIZE, SIZE)  # fixed batch: the app runs crops in parallel, one each
    torch.onnx.export(wrapped, (x,), args.out, input_names=["rgb"], output_names=["p_ai"],
                      external_data=False, verbose=False)
    got = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"]).run(None, {"rgb": x.numpy()})[0]
    gap = float(np.abs(got - wrapped(x).detach().numpy()).max())
    if gap > 1e-3:
        raise SystemExit(f"ONNX output differs from PyTorch by {gap}")
    print(f"exported {args.out}, temperature {c['temperature']:.3f}, max gap {gap:.1e}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, arch, lr, batch, steps in (("teacher", "vit_large_patch16_dinov3.lvd1689m", 2e-4, 64, 8000),
                                         ("student", "mobilenetv4_conv_medium", 1e-3, 128, 30000)):
        p = sub.add_parser(name)
        p.add_argument("--arch", default=arch)
        p.add_argument("--lr", type=float, default=lr)
        p.add_argument("--batch", type=int, default=batch)
        p.add_argument("--steps", type=int, default=steps)
        p.add_argument("--hours", type=float, default=math.inf, help="finish within this time, with fewer steps")
        p.add_argument("--wd", type=float, default=0.05)
        p.add_argument("--gamma", type=float, default=0.5, help="weight of the edit-consistency loss")
        p.add_argument("--val-every", type=int, default=1000)
        p.add_argument("--val-limit", type=int, default=3000)
        p.add_argument("--log-every", type=int, default=50)
        p.add_argument("--pause-after", type=float, default=math.inf, metavar="HOURS",
                       help="stop here and continue when started again with --save-every; counts all parts of the run")
        p.add_argument("--save-every", type=int, default=0, help="keep a file to continue from after an interruption")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--no-pretrained", action="store_true")
        p.add_argument("--init", help="start from this checkpoint of the same kind")
        if name == "student":
            p.add_argument("--teacher", help="distil from this checkpoint while training")
            p.add_argument("--targets", help="distil from the answers recorded by teach.py")
            p.add_argument("--hard", help="output of `mine`: sample difficult images more often")
            p.add_argument("--alpha", type=float, default=0.7)
            p.add_argument("--temp", type=float, default=2.0)
            p.add_argument("--beta", type=float, default=0.5)
            p.add_argument("--ema", type=float, default=0.999)
    p = sub.add_parser("eval")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--scales", type=int, nargs="+", default=[224, 320, 480, 768])
    p = sub.add_parser("mine")
    p.add_argument("--ckpt", required=True)
    for name in ("teacher", "student", "eval", "mine"):
        sub.choices[name].add_argument("--manifest", action="append", required=True)
        if name != "mine":
            sub.choices[name].add_argument("--holdout", action="append", default=[], help="source kept for testing")
        sub.choices[name].add_argument("--workers", type=int, default=4)
    for name in ("teacher", "student", "mine"):
        sub.choices[name].add_argument("--out", required=True)
    p = sub.add_parser("export")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"teacher": fit, "student": fit, "mine": mine, "eval": evaluate, "export": export}[args.cmd](args)


if __name__ == "__main__":
    main()
