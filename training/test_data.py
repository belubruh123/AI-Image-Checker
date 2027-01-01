"""Checks for the cleaning and augmentation code. Run: python test_data.py IMAGE_DIR [SHEET.jpg]"""
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import augment
from clean import clean


def check_clean(files):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        jobs = []

        def add(name, label=0, split=""):
            jobs.append((str(tmp / name), "t", label, split))
            return tmp / name

        for i, f in enumerate(files[:6]):
            shutil.copy(f, add(f"orig{i}.jpg"))
        shutil.copy(files[0], add("exact.jpg"))
        im = Image.open(files[1]).convert("RGB")
        im.resize((int(im.width * 0.8), int(im.height * 0.8))).save(add("near.jpg"), quality=60)
        Image.open(files[2]).convert("RGB").save(add("conflict.png", 1))
        shutil.copy(files[5], add("leak.jpg", split="train"))
        jobs[5] = (*jobs[5][:3], "test")
        raw = Path(files[3]).read_bytes()
        add("cut.jpg").write_bytes(raw[:len(raw) // 2])
        Image.new("RGB", (400, 400), (90, 90, 90)).save(add("blank.png"))
        im.resize((120, 120)).save(add("tiny.jpg"))
        got = {Path(r["path"]).name: r["reason"] for r in clean(jobs, 2)}
    want = {"orig0.jpg|exact.jpg": "duplicate", "near.jpg": "duplicate", "orig2.jpg": "label_conflict",
            "conflict.png": "label_conflict", "blank.png": "blank", "tiny.jpg": "too_small", "leak.jpg": "duplicate"}
    for names, reason in want.items():
        assert sum(got[n] == reason for n in names.split("|")) == 1, (names, reason, got)
    assert got["cut.jpg"].startswith("corrupt"), got
    assert all(got[f"orig{i}.jpg"] == "" for i in (1, 3, 4, 5)), got
    print("clean: ok")


def check_augment(files, sheet):
    imgs = [np.asarray(Image.open(f).convert("RGB")) for f in files[:24]]
    for i, im in enumerate(imgs):
        for a, b in zip(*(augment.train_pair(im, np.random.default_rng(i)) for _ in range(2))):
            assert a.shape == (224, 224, 3) and a.dtype == np.uint8 and (a == b).all()
            assert a.std() > 1, "augmentation destroyed the image"
    r = np.random.default_rng(0)
    base = augment.crop(imgs[0], 246)
    timed = {"recapture": lambda: augment.recapture(base, r),
             "train_pair": lambda: augment.train_pair(imgs[r.integers(24)], r)}
    for name, edit in augment.EDITS.items():
        timed[name] = lambda edit=edit: edit(base, r)
        assert edit(base, r).shape == base.shape
    for name, fn in timed.items():
        t = time.perf_counter()
        for _ in range(60):
            fn()
        print(f"{name}: {(time.perf_counter() - t) / 60 * 1e3:.1f} ms")
    if sheet:
        rows = []
        for im in imgs[:5]:
            c = augment.crop(im, 320)
            row = [c] + [edit(c, r) for edit in augment.EDITS.values()] + list(augment.train_pair(im, r))
            rows.append(np.hstack([cv2.resize(x, (200, 200), interpolation=cv2.INTER_AREA) for x in row]))
        Image.fromarray(np.vstack(rows)).save(sheet, quality=92)
    print("augment: ok")


if __name__ == "__main__":
    found = sorted(Path(sys.argv[1]).glob("*.jpg"))
    found = [f for f in found[:60] if min(Image.open(f).size) >= 330]
    check_clean(found)
    check_augment(found, sys.argv[2] if len(sys.argv) > 2 else None)
