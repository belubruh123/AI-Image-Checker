"""Time the training steps with random pictures, to choose a schedule that fits in one session."""
import sys
import time
from multiprocessing import Pool

import numpy as np
import requests
import torch

sys.path.insert(0, ".")
import augment
from models import Student, Teacher


def augmented(seed):
    r = np.random.default_rng(seed)
    img = np.kron(r.integers(0, 255, (64, 64, 3), np.uint8), np.ones((16, 16, 1), np.uint8))
    return [augment.train_pair(img, r, 224, float(np.exp(r.uniform(5.5, 6.9)))) and 1 for _ in range(40)]


def speed(step, n, size):
    for i in range(n + 3):
        if i == 3:
            torch.cuda.synchronize(), (start := time.time())
        step()
    torch.cuda.synchronize()
    return n * size / (time.time() - start)


def trainer(model, size, parallel=False):
    model = model.cuda().to(memory_format=torch.channels_last).train()
    run = torch.nn.DataParallel(model) if parallel else model
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], 1e-4)
    scaler = torch.amp.GradScaler()
    x, y = torch.rand(size, 3, 224, 224).cuda().contiguous(memory_format=torch.channels_last), torch.ones(size).cuda()

    def step():
        with torch.autocast("cuda", torch.float16):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(run(x)[0], y)
        scaler.scale(loss).backward()
        scaler.step(opt), scaler.update(), opt.zero_grad()
    return step


if __name__ == "__main__":
    start = time.time()
    with Pool(4) as pool:
        pool.map(augmented, range(16))
    print(f"augmentation: {16 * 40 / (time.time() - start):.0f} pairs/s on 4 processes", flush=True)
    print(f"student: {speed(trainer(Student(pretrained=True), 128), 20, 128):.0f} views/s on one GPU", flush=True)
    for arch in ("vit_base_patch16_dinov3.lvd1689m", "vit_large_patch16_dinov3.lvd1689m"):
        t = Teacher(arch)
        for parallel in (False, True):
            torch.cuda.empty_cache()
            print(f"{arch} LoRA training: {speed(trainer(t, 64, parallel), 8, 64):.0f} views/s, {1 + parallel} GPU, "
                  f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        x = torch.rand(64, 3, 224, 224).cuda()
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            print(f"{arch} forward: {speed(lambda: t(x), 10, 64):.0f} views/s", flush=True)
            half = t(x)[1].float()
        with torch.inference_mode():  # DINOv3 has very large activations, which 16-bit floats may not hold
            same = torch.cosine_similarity(half, t(x[:64])[1].float()).min()
        print(f"{arch} 16-bit: finite {bool(half.isfinite().all())}, lowest cosine to 32-bit {same:.4f}", flush=True)
    r = requests.get("https://huggingface.co/datasets/ComplexDataLab/OpenFake/resolve/main/core/test-00000-of-00013.parquet",
                     headers={"Range": "bytes=0-300000000"}, timeout=120)
    start = time.time()
    r = requests.get("https://huggingface.co/datasets/ComplexDataLab/OpenFake/resolve/main/core/test-00000-of-00013.parquet",
                     headers={"Range": "bytes=300000001-600000000"}, timeout=120)
    print(f"download: {len(r.content) / 1e6 / (time.time() - start):.0f} MB/s, status {r.status_code}", flush=True)
