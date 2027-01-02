"""The views of a picture must be the same in training, in the app (app/src/classifier.rs) and on the website.

    python test_views.py
"""
import json
import subprocess
from pathlib import Path

import numpy as np

from train import SIZE, views

PLACES = {(224, 224): [(0, 0)], (224, 448): [(0, 0), (0, 224)], (300, 224): [(38, 0)],
          (768, 1365): [(272, 570), (56, 186), (0, 0), (544, 1141), (0, 87)]}


def test_places():
    for (h, w), want in PLACES.items():
        y, x = np.mgrid[:h, :w]
        img = np.dstack([y % 256, x % 256, y // 256 * 16 + x // 256]).astype(np.uint8)
        got = views(img)
        assert len(got) == len(want) and all(v.shape == (SIZE, SIZE, 3) for v in got)
        for i, (v, (a, b)) in enumerate(zip(got, want)):
            if len(want) < 5 or i in (0, 2, 3):  # the other two are made smaller, so their pixels are new
                assert (v == img[a:a + SIZE, b:b + SIZE]).all()


def test_website_agrees():
    code = "import('%s').then(({views}) => console.log(JSON.stringify(%s.map(([h, w]) => views(h, w).map((v) => [v.y, v.x])))))"
    module = Path(__file__).parents[1] / "web" / "detector.js"
    out = subprocess.run(["node", "-e", code % (module, [list(k) for k in PLACES])], capture_output=True, text=True, check=True)
    assert [[tuple(p) for p in v] for v in json.loads(out.stdout)] == list(PLACES.values())


if __name__ == "__main__":
    test_places()
    test_website_agrees()
    print("ok")
