"""Label-blind augmentation.

Nothing here knows whether an image is real or AI, so file format, size, compression,
watermarks and re-photographing cannot become shortcuts for the label.
"""
import cv2
import numpy as np

cv2.setNumThreads(0)
INTERP = [cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4]
FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX]
LETTERS = np.array(list("ABCDEFGHIKLMNOPRSTUVWXYZabcdefghiklmnoprstuvwxyz0123456789.@"))


def swap(img):
    """RGB to BGR or back, far faster than img[..., ::-1]."""
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def encode(img, kind, quality):
    flag = cv2.IMWRITE_JPEG_QUALITY if kind == ".jpg" else cv2.IMWRITE_WEBP_QUALITY
    _, buf = cv2.imencode(kind, swap(img), [flag, int(quality)])
    return swap(cv2.imdecode(buf, cv2.IMREAD_COLOR))


def stamp_mark(img, r):
    """Draw an invented watermark. Used on real and AI images with the same odds."""
    h, w = img.shape[:2]
    s = min(h, w)
    layer = img.copy()
    color = (255, 255, 255) if r.random() < 0.6 else tuple(int(c) for c in r.integers(0, 256, 3))
    size = r.uniform(0.04, 0.14) * s
    m = 0.03 * s
    if r.random() < 0.8:  # a corner, usually the bottom right
        right, bottom = r.random() < 0.7, r.random() < 0.8
        x = w - m - size if right else m
        y = h - m - size if bottom else m
    else:
        x, y = r.uniform(0, w - size), r.uniform(0, h - size)
    kind = r.integers(0, 4)
    if kind == 0:  # four-point sparkle
        t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        p = np.stack([np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 3,
                      np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 3], 1)
        p = (p * size / 2 + [x + size / 2, y + size / 2]).astype(np.int32)
        cv2.fillPoly(layer, [p], color, cv2.LINE_AA)
    elif kind == 1:  # row of colour blocks
        b = max(2, int(size / 4))
        for i in range(5):
            c = tuple(int(v) for v in r.integers(0, 256, 3))
            x0 = int(min(x, w - 5 * b)) + i * b
            cv2.rectangle(layer, (x0, int(y + size - b)), (x0 + b, int(y + size)), c, -1)
    else:
        text = "".join(r.choice(LETTERS, r.integers(4, 14)))
        font, thick = int(r.choice(FONTS)), max(1, int(s / 300))
        scale = size / 60
        tw = cv2.getTextSize(text, font, scale, thick)[0][0]
        if kind == 2:
            spots = [(int(max(0, min(x, w - tw - m))), int(y + size))]
        else:  # tiled across the picture
            step = int(max(tw * 1.5, 40)), int(max(size * 3, 40))
            spots = [(i, j) for j in range(step[1] // 2, h, step[1]) for i in range(0, w, step[0])]
        for spot in spots:
            cv2.putText(layer, text, spot, font, scale, color, thick, cv2.LINE_AA)
    alpha = r.uniform(0.15, 0.95)
    return cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)


def hide_marks(img, r):
    """Crop borders and cover corners, where visible watermarks usually sit."""
    h, w = img.shape[:2]
    if r.random() < 0.6:
        t, b = (r.uniform(0, 0.12, 2) * h).astype(int)
        l, rr = (r.uniform(0, 0.12, 2) * w).astype(int)
        img = img[t:h - b, l:w - rr]
        h, w = img.shape[:2]
    img = img.copy()
    if r.random() < 0.5:
        for right, bottom in ((0, 0), (0, 1), (1, 0), (1, 1)):
            if r.random() < 0.5:
                continue
            bh, bw = int(r.uniform(0.05, 0.2) * h), int(r.uniform(0.08, 0.28) * w)
            y, x = (h - bh) * bottom, (w - bw) * right
            box = img[y:y + bh, x:x + bw]
            fill = r.integers(0, 3)
            if fill == 0:
                box[:] = box.reshape(-1, 3).mean(0).astype(np.uint8)
            elif fill == 1:
                box[:] = cv2.GaussianBlur(box, (0, 0), max(3, bh / 6))
            else:
                sy, sx = r.integers(0, h - bh + 1), r.integers(0, w - bw + 1)
                box[:] = img[sy:sy + bh, sx:sx + bw].copy()
    return img


def delivery(img, r):
    """What a website or video player does to a picture: recompress, once or twice."""
    for _ in range(1 + (r.random() < 0.3)):
        kind = ".jpg" if r.random() < 0.7 else ".webp"
        img = encode(img, kind, r.uniform(45, 97))
    if r.random() < 0.15:
        img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.3, 1.2))
    return img


def recapture(img, r):
    """Simulate photographing a screen with a phone: LCD grid, moire, tilt, glare, noise, JPEG."""
    h, w = img.shape[:2]
    k = 3
    light = (img.astype(np.float32) / 255) ** 2.2
    lcd = cv2.resize(light, (w * k, h * k), interpolation=cv2.INTER_NEAREST)
    strength = r.uniform(0.15, 0.9)
    grid = np.full((h * k, w * k, 3), 1 - strength, np.float32)
    order = (0, 1, 2) if r.random() < 0.7 else (2, 1, 0)
    for c in range(3):
        grid[:, order[c]::k, c] += strength * k
    grid[k - 1::k] *= 1 - 0.5 * strength  # dark gap between pixel rows
    lcd = cv2.GaussianBlur(lcd * grid, (0, 0), r.uniform(0.6, 1.5))

    # The source corners sit inside the picture, so the tilt never exposes a black border.
    inset = r.uniform(0.0, 0.07, (4, 2)) * [w * k, h * k]
    sign = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    src = np.array([[0, 0], [w * k, 0], [w * k, h * k], [0, h * k]]) + inset * sign
    zoom = r.uniform(0.85, 1.5)
    ow, oh = int(w * zoom), int(h * zoom)
    dst = np.array([[0, 0], [ow, 0], [ow, oh], [0, oh]])
    mat = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    out = cv2.warpPerspective(lcd, mat, (ow, oh), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)
    out = cv2.GaussianBlur(out, (0, 0), r.uniform(0.35, 1.3))

    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    yy, xx = yy / oh - 0.5, xx / ow - 0.5
    out *= (1 - r.uniform(0, 0.6) * (xx ** 2 + yy ** 2))[..., None]
    if r.random() < 0.4:
        gx, gy, gs = r.uniform(-0.5, 0.5), r.uniform(-0.5, 0.5), r.uniform(0.08, 0.35)
        glare = r.uniform(0.05, 0.4) * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * gs ** 2))
        out += glare[..., None]
    out *= r.uniform(0.85, 1.15, 3).astype(np.float32) * r.uniform(0.75, 1.2)
    noise = r.standard_normal(out.shape, np.float32)
    out = np.clip(out, 0, 1)
    out += noise * np.sqrt(out * r.uniform(0.0001, 0.002) + r.uniform(0, 0.00005))
    out = (np.clip(out, 0, 1) ** (1 / r.uniform(1.9, 2.5)) * 255).astype(np.uint8)
    return encode(out, ".jpg", r.uniform(60, 96))


def crop(img, size, r=None):
    h, w = img.shape[:2]
    if min(h, w) < size:
        f = size / min(h, w)
        img = cv2.resize(img, (max(size, round(w * f)), max(size, round(h * f))),
                         interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]
    y = (h - size) // 2 if r is None else r.integers(0, h - size + 1)
    x = (w - size) // 2 if r is None else r.integers(0, w - size + 1)
    return img[y:y + size, x:x + size]


def recolor(img, r):
    """Brightness, contrast, gamma, white balance, saturation, hue and opacity edits."""
    x = img.astype(np.float32) / 255
    x = x ** r.uniform(0.6, 1.6) * r.uniform(0.85, 1.15, 3).astype(np.float32)
    x = (x - 0.5) * r.uniform(0.55, 1.5) + 0.5 + r.uniform(-0.15, 0.15)
    gray = x @ np.array([0.299, 0.587, 0.114], np.float32)
    x = gray[..., None] + (x - gray[..., None]) * (0 if r.random() < 0.06 else r.uniform(0.3, 1.8))
    if r.random() < 0.3:
        hsv = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0] + r.uniform(-30, 30)) % 360
        x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if r.random() < 0.3:  # shown semi-transparently over a flat page colour
        a = r.uniform(0.5, 1)
        x = x * a + r.random(3, np.float32) * (1 - a)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def refrequency(img, r):
    """Random smooth gain per radial frequency, sometimes with one band suppressed."""
    h, w = img.shape[:2]
    radius = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]) / 0.7072
    gain = np.interp(radius, np.linspace(0, 1, 7), np.r_[1, np.exp(r.uniform(-0.7, 0.5, 6))])
    if r.random() < 0.5:
        center, width = r.uniform(0.15, 1), r.uniform(0.02, 0.12)
        gain *= 1 - r.uniform(0.5, 1) * np.exp(-((radius - center) / width) ** 2)
    out = np.fft.irfft2(np.fft.rfft2(img, axes=(0, 1)) * gain[..., None], (h, w), axes=(0, 1))
    return np.clip(out, 0, 255).astype(np.uint8)


def rescale(img, r, low=0.35):
    """Shrink and enlarge again: a low-resolution copy, or an upscaled upload."""
    h, w = img.shape[:2]
    f = r.uniform(low, 1)
    small = cv2.resize(img, (max(8, round(w * f)), max(8, round(h * f))), interpolation=int(r.choice(INTERP)))
    return cv2.resize(small, (w, h), interpolation=int(r.choice(INTERP[1:])))


def noisy(img, r):
    noise = r.standard_normal(img.shape, np.float32) * r.uniform(1, 14)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def filtered(img, r):
    """Denoise or sharpen, like a beauty filter or an upscaler's post-processing."""
    if r.random() < 0.5:
        return cv2.medianBlur(img, 3) if r.random() < 0.5 else cv2.bilateralFilter(img, 5, 30, 3)
    return cv2.addWeighted(img, 1 + (a := r.uniform(0.3, 1.5)), cv2.GaussianBlur(img, (0, 0), 1.2), -a, 0)


EDITS = {"recolor": recolor, "refrequency": refrequency, "rescale": rescale, "noise": noisy,
         "filter": filtered}


def degrade(img, r, p_recapture=0.25):
    """One to three random edits, then a website's recompression or a photo of the screen."""
    names = list(EDITS)
    for name in r.choice(names, r.integers(0, 4), replace=False):
        img = EDITS[name](img, r)
    if r.random() < p_recapture:
        return recapture(img, r)
    return delivery(img, r) if r.random() < 0.85 else img


def train_pair(img, r, size=224, short=375):
    """The same crop twice: nearly untouched, and heavily edited.

    `short` is the display size. Draw it independently of the label (see ScaleSampler).
    """
    if r.random() < 0.3:
        img = stamp_mark(img, r)
    if r.random() < 0.7:
        img = hide_marks(img, r)
    h, w = img.shape[:2]
    f = min(1.0, short / min(h, w))
    img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=int(r.choice(INTERP)))
    img = crop(img, int(size * 1.1), r)
    if r.random() < 0.5:
        img = cv2.flip(img, 1)
    mild = encode(img, ".jpg", r.uniform(75, 97))
    return crop(mild, size).copy(), crop(degrade(img, r), size).copy()
