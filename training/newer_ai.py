"""AI pictures from newer generators than OpenFake's training part has, each labelled with its generator.

    python newer_ai.py --out ../data/extra

source       what
rapidata     Rapidata's human preference sets: Flux 2 pro, Hunyuan Image 2.1, Imagen 4 ultra, Seedream 3 and older rivals
gpt_image    GPT pictures in many styles (their version is not stated), and GPT Image 2 posts
banana       Nano Banana and Nano Banana Pro
qwen21       Qwen-Image 2.1
niji         Midjourney's anime model
posts_more   more GPT Image 2 and Nano Banana Pro posts, without screenshots and without Google's mark in the corner

Generators in UNSEEN stay out of training on purpose, so the locked test can still tell how the detector does
on a generator it has never met. Copies of locked pictures are dropped later by clean.py.
"""
import argparse
import hashlib
import json
import random
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from extra_real import by_key, download, store
from hfparquet import HUB, RangeFile, list_files, session

UNSEEN = {"aurora", "ernie", "flux.2-klein-9b", "frames", "halfmoon", "ideogram-2", "ideogram-4", "illustrious",
          "krea", "lightning", "lumina", "midjourney-7", "recraft", "seedream-5", "sora", "veo", "wan-2.5", "z-image"}
RAPIDATA = {"flux-2-pro-25-11-25": "flux-2-pro", "hunyuan-image-2.1": "hunyuan-image-2.1", "imagen-4-ultra-24-7-25": "imagen-4-ultra",
            "seedream-3-24-7-25": "seedream-3", "midjourney-5.2": "midjourney-5.2", "janus-7b": "janus-7b",
            "stable-diffusion-3": "stable-diffusion-3", "flux-1-pro": "flux-1-pro", "4o-26-3-25": "gpt-4o-image"}
REDRAWN = ("attached", "upload", "reference", "original", "this photo", "this image", "the photo", "the image", "before", "screenshot")


def groups(repo, folders, want, rng):
    """`want` random (file, row group) pairs, spread over the files."""
    files = [f for folder in folders for f in list_files(repo, folder)]
    rng.shuffle(files)
    out = []
    while len(out) < want:
        for path, size in files:
            out.append((repo, path, size))
            if len(out) == want:
                break
    return [(*f, rng.random()) for f in out]


def read(job, columns):
    repo, path, size, at = job
    f = pq.ParquetFile(RangeFile(repo, path, size))
    return f.read_row_group(int(at * f.metadata.num_row_groups), columns=columns).to_pylist()


def each(jobs, columns, threads=3):
    with ThreadPoolExecutor(threads) as pool:
        for rows in pool.map(lambda j: read(j, columns), jobs):
            yield from rows


def rapidata(n, rng):
    got = {}  # the same picture is compared with several rivals
    jobs = [j for s in ("Flux-2-pro", "HunyuanImage-2.1", "Imagen-4-ultra-24-7-25", "Seedream-3")
            for j in groups(f"Rapidata/{s}_t2i_human_preference", ["data"], 26 * n, rng)]
    rng.shuffle(jobs)
    for r in each(jobs, ["prompt", "image1", "image2", "model1", "model2"]):
        for side in "12":
            name = RAPIDATA.get(r["model" + side])
            data = r["image" + side]["bytes"]
            mark = hashlib.sha1(data).digest()
            if name and mark not in got.setdefault(name, set()) and len(got[name]) < 1500 * n:
                got[name].add(mark)
                yield data, r["prompt"], name


class Screenshots:
    """Finds posts that show a program or a comparison rather than one generated picture."""
    SHOWS = ["a screenshot of a chat with an assistant", "a screenshot of a search engine", "a screenshot of a web page",
             "a screenshot of a computer program", "several pictures side by side with the name of each above it"]
    OTHER = ["a photo", "a portrait photo", "a product photo", "an illustration", "an anime drawing", "a painting", "a poster",
             "an infographic", "a 3d render", "a logo", "a comic", "a magazine cover", "a character sheet"]

    def __init__(self):
        from transformers import CLIPModel, CLIPTokenizerFast

        from style import NAME, features
        self.net, self.features = CLIPModel.from_pretrained(NAME).eval(), features
        words = CLIPTokenizerFast.from_pretrained(NAME)(self.SHOWS + self.OTHER, padding=True, return_tensors="pt")
        self.text = features(self.net.get_text_features(**words)).detach()

    def __call__(self, img):
        import torch
        x = cv2.cvtColor(cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (x / 255 - (0.4815, 0.4578, 0.4082)) / (0.2686, 0.2613, 0.2758)
        with torch.inference_mode():
            seen = self.features(self.net.get_image_features(pixel_values=torch.from_numpy(x).permute(2, 0, 1)[None].float()))
        return float((100 * seen @ self.text.T).softmax(-1)[0, :len(self.SHOWS)].sum()) > 0.5


def posts(name, n, rng):
    """Pictures posted with their prompt. Posts that show a picture they started from are left out."""
    repo = f"Goku-OpenLab/{name}-prompts-datasets"
    lines = session().get(f"{HUB}/datasets/{repo}/resolve/main/metadata.jsonl", timeout=300).content.split(b"\n")
    jobs = []
    for r in map(json.loads, filter(None, lines)):
        images = (r.get("media") or {}).get("images") or []
        prompt = (r.get("raw_p") or "").lower()
        safe = "safe for work" in str((r.get("spec") or {}).get("safety_rating")).lower()
        named = (r.get("model_info") or {}).get("name") == name
        if len(images) == 1 and safe and prompt and named and not any(w in prompt for w in REDRAWN):
            jobs.append((f"{HUB}/datasets/{repo}/resolve/main/{images[0]}", r["id"]))
    print(f"{name}: {len(jobs)} of {len(lines)} posts fit", flush=True)
    for data, key in download(rng.sample(jobs, min(len(jobs), 900 * n))):
        yield data, key, name


def members(repo, path, want, mode):
    """The first files of a remote tar archive, without loading the rest of it."""
    with session().get(f"{HUB}/datasets/{repo}/resolve/main/{path}", stream=True, timeout=120) as r:
        r.raise_for_status()
        with tarfile.open(fileobj=r.raw, mode=mode) as tar:
            for m in tar:
                if m.isfile():
                    yield m.name, tar.extractfile(m).read()
                    want -= 1
                    if want <= 0:
                        return


def gpt_image(n, rng):
    repo = "winrisef/gpt-generated-image-collection"
    for k in rng.sample(range(2, 103), 14 * n):
        try:
            for name, data in members(repo, f"images/GPT/archives/{k:04d}-jpeg.tar.xz", 120, "r|xz"):
                if name.lower().endswith((".jpg", ".jpeg")):
                    yield data, f"{k}", "gpt-image"  # one batch shares one theme, so it stays in one split
        except Exception as e:
            print(f"gpt_image: archive {k} left out, {type(e).__name__}: {str(e)[:100]}", flush=True)
    yield from posts("gpt-image-2", n, rng)


def banana(n, rng):
    for r in each(groups("kaupane/nano-banana-pro-gen", ["data"], 25, rng), ["image", "prompt"]):
        yield r["image"]["bytes"], r["prompt"], "nano-banana-pro"
    yield from posts("nano-banana-pro", n, rng)
    for r in each(groups("bitmind/nano-banana", ["data"], 18 * n, rng), ["id", "image"]):
        yield r["image"]["bytes"], str(r["id"]), "nano-banana"


def qwen21(n, rng):
    repo = "visual-memory/Persona-Modality-Mapping-Qwen-Image-2.1"
    folders = ["data/description", "data/enhanced_description", "data/persona", "data/qwen_pe_prompt", "data/flux_pup_prompt"]
    for r in each(groups(repo, folders, 32 * n, rng), ["persona-id", "persona-image"]):
        yield r["persona-image"]["bytes"], str(r["persona-id"]), "qwen-image-2.1"


def niji(n, rng):
    for k in rng.sample(range(540), 16 * n):
        pair = {}
        for name, data in members("CaptionEmporium/midjourney-niji-1m-llavanext", f"wds/train-{k:06d}.tar", 600, "r|"):
            key, kind = name.rsplit(".", 1)
            pair.setdefault(key, {})[kind] = data
            if len(pair[key]) == 2:
                both = pair.pop(key)
                if "niji" in json.loads(both["json"]).get("original_text", "").lower():
                    yield both["jpg"], key, "niji"


def posts_more(n, rng):
    shows, left = Screenshots(), 0
    for name in ("gpt-image-2", "nano-banana-pro"):
        for data, key, _ in posts(name, 5 * n, rng):
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None or shows(img):
                left += 1
                continue
            yield img[:int(len(img) * 0.9)] if name == "nano-banana-pro" else img, key, name
    print(f"posts_more: {left} screenshots left out", flush=True)


def collect(source, out, n):
    count, seen, start = {}, set(), time.time()
    try:
        for data, key, name in source(n, random.Random(source.__name__)):
            if any(name.startswith(u) for u in UNSEEN):
                raise ValueError(f"{name} must stay unseen")
            ready = isinstance(data, np.ndarray)
            mark = hashlib.sha1(data.tobytes() if ready else data).digest()
            img = None if mark in seen else data if ready else cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            seen.add(mark)
            if img is not None:
                split = by_key(key, 1, val=4, human=0)
                store(img, split, "ai", name, out, compact=split == "train")
                count[name, split] = count.get((name, split), 0) + 1
    except Exception as e:
        print(f"{source.__name__}: stopped by {type(e).__name__}: {str(e)[:200]}", flush=True)
    print(f"{source.__name__}: {count} in {time.time() - start:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--times", type=int, default=1)
    ap.add_argument("--only", nargs="+", default=[])
    args = ap.parse_args()
    chosen = [s for s in (rapidata, gpt_image, banana, qwen21, niji, posts_more)
              if (s.__name__ in args.only if args.only else s is not posts_more)]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda s: collect(s, args.out, args.times), chosen))


if __name__ == "__main__":
    main()
