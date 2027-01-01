"""Label every picture's style with CLIP, so training can balance real and AI inside each style.

Without this, a style that is mostly AI in the data (anime, say) becomes a cue by itself.

    python style.py --manifest ../data/manifest.parquet
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPTokenizerFast

from train import read_rgb

NAME = "openai/clip-vit-base-patch32"
STYLES = {
    "photo": ["a photo", "a photograph of a person", "a photograph of a place", "a close-up photo of an object"],
    "anime": ["an anime screenshot", "an anime drawing of a girl", "a manga style illustration", "a pokemon drawing"],
    "cartoon": ["a cartoon", "a western animated tv show", "a comic strip", "clip art"],
    "painting": ["an oil painting", "a watercolor painting", "a classical painting", "a pencil sketch"],
    "fantasy": ["fantasy concept art", "a digital painting of a fantasy character", "trading card game artwork"],
    "render": ["a video game screenshot", "a 3d render", "a computer generated 3d scene"],
    "graphic": ["an infographic with text", "a screenshot of a mobile app", "a poster with text", "a logo"],
}


class Small(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = read_rgb(self.paths[i])
        h, w = img.shape[:2]
        s = min(h, w)
        img = img[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(img.copy()).permute(2, 0, 1)


def features(out):
    return torch.nn.functional.normalize(out if torch.is_tensor(out) else out.pooler_output, dim=-1)


@torch.inference_mode()
def label(paths, workers, batch=64):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(NAME).eval().to(dev)
    words = CLIPTokenizerFast.from_pretrained(NAME)
    names, texts = list(STYLES), [t for v in STYLES.values() for t in v]
    of = torch.tensor([i for i, v in enumerate(STYLES.values()) for _ in v], device=dev)
    text = features(model.get_text_features(**words(texts, padding=True, return_tensors="pt").to(dev)))
    mean = torch.tensor([0.4815, 0.4578, 0.4082], device=dev).view(3, 1, 1)
    std = torch.tensor([0.2686, 0.2613, 0.2758], device=dev).view(3, 1, 1)
    out = []
    for x in DataLoader(Small(paths), batch, num_workers=workers):
        image = features(model.get_image_features(pixel_values=(x.to(dev).float() / 255 - mean) / std))
        p = (100 * image @ text.T).softmax(-1)
        out += torch.zeros(len(x), len(names), device=dev).index_add_(1, of, p).argmax(-1).tolist()
    return [names[i] for i in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    table = pq.read_table(args.manifest)
    rows = table.to_pylist()
    known = {r["path"]: r["style"] for r in rows if r.get("style")}
    todo = [r["path"] for r in rows if r["path"] not in known]
    folder = args.manifest.parent  # packed pictures are listed relative to the manifest
    known.update(zip(todo, label([str(folder / p) if ":" in p else p for p in todo], args.workers) if todo else []))
    if "style" in table.column_names:
        table = table.drop_columns(["style"])
    table = table.append_column("style", pa.array([known[r["path"]] for r in rows]))
    part = args.manifest.with_suffix(".part")
    pq.write_table(table, part)
    part.rename(args.manifest)
    n = Counter((known[r["path"]], r["label"]) for r in rows if r["split"] == "train")
    for s in STYLES:
        print(f"{s:9s} {n[s, 0]:6d} real {n[s, 1]:6d} AI")


if __name__ == "__main__":
    main()
