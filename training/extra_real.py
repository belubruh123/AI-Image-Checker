"""Human-made pictures of every style for the real class, each from before 2022 or from a known production.

AI pictures are posted as human-made everywhere since 2022, so a picture is used only when its date or
its origin is on record. Without enough styles here, "drawing" or "anime" itself becomes a cue for AI.

    python extra_real.py --out ../data/extra                   everything this machine can reach
    python extra_real.py --out ../data/extra --only photo      some sources

source        what                                      why it is human-made
painting      WikiArt                                   historical artworks
card_art      Magic: The Gathering illustrations        card released before 2022
pokemon_card  Pokemon cards                             set released before 2022
anime_frame   frames of five TV series                  aired before 2022
anime_art     Danbooru drawings, rated general          posted before 2022
game_screen   ten well-known video games                recorded before 2022
app_screen    RICO phone screens                        collected in 2017
infographic   InfographicVQA                            collected by 2021
photo         Open Images                               photographed before 2018
photo_large   Unsplash Lite                             submitted before 2022
photo_2k      Flickr2K                                  published in 2017

Split by file hash, or by series, game or card set where pictures resemble each other, into train, val
and a locked `human` test. Photos have their own locked test in OpenFake, so none go into `human`.
"""
import argparse
import csv
import datetime
import hashlib
import io
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import pyarrow.parquet as pq

from hfparquet import HUB, RangeFile, get, list_files
from openfake_pull import COMPACT, encode, group_images

LIMIT = "2022-01-01"
CARDS = "https://raw.githubusercontent.com/cardcorpus/pokemon-card-dataset/main/v1/sets/english.json"
OPEN_IMAGES = "https://storage.googleapis.com/openimages/2018_04"
SHOWS = {  # archive in Fitsd/anime_video_and_anime_screenshots: split
    "akame_ga_kill!/1-24TV-Raw_SS.zip": "train",  # 2014
    "kimetsu_no_yaiba/S01E01-13-Raw_SS.zip": "train",  # 2019
    "mushoku_tensei/S1TV01-23-Raw_SS.zip": "train",  # 2021
    "(Cike Wu Liu Qi - S01 - S03 MULTI (VF-VO) [1080p]/S01-Raw_SS.zip": "val",  # 2018
    "go-toubun_no_hanayome/[Nekomoe kissaten&VCB-Studio] Go-Toubun no Hanayome S2 [Ma10p_1080p]-Raw_SS.zip": "human",  # 2021
}
GAMES = {1: "human", 9: "human", 4: "val"}  # Apex Legends, Terraria; Free Fire


def by_key(key, times, val=10, human=15):
    """A split that depends only on `key`. The val and human parts stay as large when `times` grows."""
    bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 1000
    return "human" if bucket < human * 10 / times else "val" if bucket < (human + val) * 10 / times else "train"


def parquet(repo, folder, columns, keep, want, most, rng, image="image"):
    """Yield (image bytes, other columns) of random rows that pass `keep`, from at most `most` row groups."""
    files, groups = list_files(repo, folder), []
    rng.shuffle(files)
    for path, size in files:
        md = pq.ParquetFile(RangeFile(repo, path, size)).metadata
        here = [(path, size, g) for g in range(md.num_row_groups)]
        groups += rng.sample(here, min(len(here), max(1, most // min(len(files), 3))))
        if len(groups) >= most:
            break
    share = -(-want // len(groups))
    for path, size, g in groups:
        f = pq.ParquetFile(RangeFile(repo, path, size))
        group = f.metadata.row_group(g)
        rest = f.read_row_group(g, columns=columns).to_pylist() if columns else [{}] * group.num_rows
        rows = [i for i, r in enumerate(rest) if keep(r)]
        rows = sorted(rng.sample(rows, min(len(rows), share)))
        chunk = next(c for i in range(group.num_columns) if (c := group.column(i)).path_in_schema.endswith("bytes"))
        if image == "image" and chunk.compression == "UNCOMPRESSED" and not chunk.has_dictionary_page:
            yield from ((data, rest[i]) for i, data in group_images(RangeFile(repo, path, size), chunk, rows))
        else:
            pictures = f.read_row_group(g, columns=[image])[image]
            for i in rows:
                v = pictures[i].as_py()
                v = v[0] if isinstance(v, list) and v else v
                if v:
                    yield v["bytes"], rest[i]


def download(jobs):
    """Yield (bytes, key) for the addresses that still exist."""
    def one(job):
        try:
            return get(job[0], tries=3).content, job[1]
        except Exception:  # some old pictures have been taken down
            return None
    with ThreadPoolExecutor(12) as pool:
        yield from filter(None, pool.map(one, jobs))


def painting(n, rng, times):
    for data, _ in parquet("huggan/wikiart", "data", [], lambda r: True, 900 * n, 3 * n, rng):
        yield data, None


def card_art(n, rng, times):
    limit = datetime.datetime.fromisoformat(LIMIT + "+00:00").timestamp()

    def old(r):
        t = r["released_at"]
        while t and abs(t) > 1e10:  # stored in seconds, or a finer unit
            t /= 1000
        return t is not None and t < limit
    for data, _ in parquet("TrevorJS/mtg-scryfall-cropped-art", "data", ["released_at"], old, 900 * n, 15 * n, rng):
        yield data, None


def pokemon_card(n, rng, times):
    day = {s["id"]: s["released"]["date"] for s in get(CARDS).json()["sets"] if (s.get("released") or {}).get("date")}
    for data, r in parquet("cardcorpus/pokemon-card-pictures", "data", ["set_id"],
                           lambda r: day.get(r["set_id"], "9999") < LIMIT, 1500 * n, 30 * n, rng):
        yield data, by_key(r["set_id"], times)


def anime_frame(n, rng, times):
    repo = "Fitsd/anime_video_and_anime_screenshots"
    tree = get(f"{HUB}/api/datasets/{repo}/tree/main?recursive=true&limit=1000").json()
    size = {f["path"]: f.get("size") for f in tree}
    for path, split in SHOWS.items():
        z = zipfile.ZipFile(io.BufferedReader(RangeFile(repo, quote(path), size[path]), 1 << 18))
        frames = [i for i in z.infolist() if i.filename.lower().endswith((".jpg", ".png", ".webp"))]
        want = 170 * n if split == "train" else 90
        for i in range(want):  # spread over the whole series, so few frames are alike
            yield z.read(frames[int((i + rng.random()) * len(frames) / want)]), split


def anime_art(n, rng, times):
    repo = "deepghs/danbooru2024-sfw"
    size = {f["path"]: f["size"] for f in get(f"{HUB}/api/datasets/{repo}/tree/main").json()}["metadata.parquet"]
    f, good = pq.ParquetFile(RangeFile(repo, "metadata.parquet", size)), set()
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=["id", "created_at", "rating"]).to_pydict()
        good |= {i for i, c, r in zip(t["id"], t["created_at"], t["rating"]) if r == "g" and str(c) < LIMIT}
    jobs = []
    for part in rng.sample(range(1000), 8 * n):
        names = get(f"{HUB}/datasets/{repo}/resolve/main/images/{part:04d}.json").json()["files"]
        usable = sorted(k for k, v in names.items() if int(k.split(".")[0]) in good and v["size"] < 8e6)
        url = f"{HUB}/datasets/{repo}/resolve/main/images/{part:04d}.tar"
        for k in rng.sample(usable, min(len(usable), 150)):
            at, length = names[k]["offset"], names[k]["size"]
            jobs.append((url, {"Range": f"bytes={at}-{at + length - 1}"}))

    def one(job):
        try:
            return get(job[0], headers=job[1]).content
        except Exception:
            return None
    with ThreadPoolExecutor(8) as pool:
        yield from ((data, None) for data in pool.map(one, jobs) if data)


def game_screen(n, rng, times):
    for data, r in parquet("Bingsu/Gameplay_Images", "data", ["label"], lambda r: True, 600 * n, 4, rng):
        yield data, GAMES.get(r["label"], "train")


def app_screen(n, rng, times):
    for data, _ in parquet("bevaya/RICO-Screen2Words", "data", [], lambda r: True, 600 * n, 8 * n, rng):
        yield data, None


def infographic(n, rng, times):
    for data, _ in parquet("ayoubkirouane/infographic-VQA", "data", [], lambda r: True, 450 * n, 5 * n, rng, "images"):
        yield data, None


def photo(n, rng, times):
    rows = []
    for part in ("validation", "test"):
        text = get(f"{OPEN_IMAGES}/{part}/{part}-images-with-rotation.csv").text
        rows += [(part, r["ImageID"]) for r in csv.DictReader(io.StringIO(text))]
    for data, key in download([(f"https://open-images-dataset.s3.amazonaws.com/{p}/{i}.jpg", i)
                               for p, i in rng.sample(rows, 3000 * n)]):
        yield data, by_key(key, times, human=0)


def photo_large(n, rng, times):
    repo = "image-search-2/unsplash_lite_image_dataset"  # the March 2022 edition
    text = get(f"{HUB}/datasets/{repo}/resolve/main/photos.tsv000").text
    rows = [r for r in csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)
            if r["photo_submitted_at"] and r["photo_submitted_at"][:10] < LIMIT]
    for data, key in download([(r["photo_image_url"] + "?w=1800&q=95&fm=jpg", r["photo_id"])
                               for r in rng.sample(rows, min(len(rows), 2000 * n))]):
        yield data, by_key(key, times, human=0)


def photo_2k(n, rng, times):
    repo = "yangtao9009/Flickr2K"
    size = {f["path"]: f["size"] for f in get(f"{HUB}/api/datasets/{repo}/tree/main").json()}["Flickr2K.zip"]
    f = RangeFile(repo, "Flickr2K.zip", size)
    names = sorted(i.filename for i in zipfile.ZipFile(f).infolist() if i.filename.lower().endswith(".png"))

    def some(part):
        z = zipfile.ZipFile(io.BufferedReader(RangeFile(repo, "Flickr2K.zip", size), 1 << 20))
        return [(z.read(name), by_key(name, times, human=0)) for name in part]
    picked = rng.sample(names, min(len(names), 600 * n))
    with ThreadPoolExecutor(6) as pool:
        for part in pool.map(some, [picked[i::24] for i in range(24)]):
            yield from part


SOURCES = (painting, card_art, pokemon_card, anime_frame, anime_art, game_screen, app_screen, infographic,
           photo, photo_large, photo_2k)


def store(img, split, kind, name, out, compact):
    """Same storage as openfake_pull.py: native pixels, centre crop, JPEG 97 without subsampling."""
    dst = out / split / kind / name / f"{hashlib.sha256(img.tobytes()).hexdigest()[:20]}.jpg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(encode(img, *(COMPACT if compact else ())))


def save(data, split, name, out, times, compact):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None and b"ftypavif" in data[:32]:
        from PIL import Image
        img = cv2.cvtColor(np.asarray(Image.open(io.BytesIO(data)).convert("RGB")), cv2.COLOR_RGB2BGR)
    if img is None:
        return None
    split = split or by_key(hashlib.sha256(data).hexdigest(), times)
    store(img, split, "real", name, out, compact and split == "train")
    return split


def collect(source, out, times, compact):
    name, n, start = source.__name__, {}, time.time()
    try:
        for data, split in source(times, random.Random(name), times):
            kind = save(data, split, name, out, times, compact)
            n[kind] = n.get(kind, 0) + 1
    except Exception as e:
        print(f"{name}: stopped by {type(e).__name__}: {str(e)[:200]}", flush=True)
    print(f"{name}: {n} in {time.time() - start:.0f}s", flush=True)
    return sum(v for k, v in n.items() if k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--times", type=int, default=1, help="this many times more training pictures")
    ap.add_argument("--compact", action="store_true", help="smaller training pictures, as in openfake_pull.py")
    ap.add_argument("--only", nargs="+", default=[], metavar="SOURCE")
    args = ap.parse_args()
    chosen = [s for s in SOURCES if not args.only or s.__name__ in args.only]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda s: collect(s, args.out, args.times, args.compact), chosen))
    print(f"{sum(got)} pictures from {sum(map(bool, got))} of {len(chosen)} sources")


if __name__ == "__main__":
    main()
