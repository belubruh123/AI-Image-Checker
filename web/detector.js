// Prepares a picture for the network exactly as app/src/classifier.rs does, so both give the same answer.
export const SIZE = 224;
const MAX_SHORT = 768; // the largest scale seen in training
const MOST = 5;

/**
 * What a picture is judged by: 224 x 224 windows at (y, x) of the picture resized to h x w. Some are at its real
 * size, two show the whole picture made smaller. Mirrors `views` in training/train.py.
 */
export function views(h, w) {
  const my = h - SIZE, mx = w - SIZE, at = (y, x) => ({ h, w, y, x });
  if (Math.min(h, w) * 2 >= SIZE * 3) {
    const small = (short) => {
      const [sh, sw] = [h, w].map((side) => Math.round((side * short) / Math.min(h, w)));
      return { h: sh, w: sw, y: (sh - SIZE) >> 1, x: (sw - SIZE) >> 1 };
    };
    return [at(my >> 1, mx >> 1), small((SIZE * 3) / 2), at(0, 0), at(my, mx), small(SIZE)];
  }
  const n = Math.min(MOST, Math.max(1, Math.round(Math.max(h, w) / SIZE)));
  return Array.from({ length: n }, (_, i) => {
    const a = n > 1 ? i / (n - 1) : 0.5;
    return at(Math.trunc(my * (h > w ? a : 0.5)), Math.trunc(mx * (w >= h ? a : 0.5)));
  });
}

/** Which source pixels make up each output pixel, and their weights. */
function taps(from, to) {
  const scale = from / to, shrink = scale > 1;
  const reach = shrink ? scale / 2 : 1; // box when shrinking, bilinear when enlarging
  return Array.from({ length: to }, (_, i) => {
    const centre = (i + 0.5) * scale;
    const first = Math.max(0, Math.trunc(centre - reach + 0.5));
    const last = Math.min(from, Math.trunc(centre + reach + 0.5));
    const weights = [];
    for (let s = first; s < last; s++) {
      const d = s + 0.5 - centre;
      weights.push(shrink ? (d > -reach && d <= reach ? 1 : 0) : Math.max(0, 1 - Math.abs(d)));
    }
    const sum = weights.reduce((a, b) => a + b, 0);
    return { first, weights: weights.map((v) => v / sum) };
  });
}

function resize(src, w, h, nw, nh) {
  const wide = new Uint8ClampedArray(nw * h * 3);
  taps(w, nw).forEach(({ first, weights }, x) => {
    for (let y = 0; y < h; y++) {
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let k = 0, at = (y * w + first) * 3 + c; k < weights.length; k++, at += 3) v += src[at] * weights[k];
        wide[(y * nw + x) * 3 + c] = v;
      }
    }
  });
  const out = new Uint8ClampedArray(nw * nh * 3), row = nw * 3, sum = new Float32Array(row);
  taps(h, nh).forEach(({ first, weights }, y) => {
    sum.fill(0);
    weights.forEach((weight, k) => {
      for (let i = 0, at = (first + k) * row; i < row; i++, at++) sum[i] += wide[at] * weight;
    });
    out.set(sum, y * row);
  });
  return out;
}

/** The picture as the network sees it: RGB, at most MAX_SHORT on its short side. */
export function prepare(rgba, w, h) {
  let rgb = new Uint8ClampedArray(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4) {
    rgb[j++] = rgba[i];
    rgb[j++] = rgba[i + 1];
    rgb[j++] = rgba[i + 2];
  }
  const short = Math.min(w, h), scale = Math.max(SIZE / short, Math.min(1, MAX_SHORT / short));
  if (scale !== 1) {
    const nw = Math.max(SIZE, Math.round(w * scale)), nh = Math.max(SIZE, Math.round(h * scale));
    rgb = resize(rgb, w, h, nw, nh);
    [w, h] = [nw, nh];
  }
  return { rgb, w, h };
}

/** One crop as the network's input: channels first, 0 to 1. */
export function cropInput({ rgb, w }, [y, x]) {
  const out = new Float32Array(3 * SIZE * SIZE);
  for (let j = 0, k = 0; j < SIZE; j++) {
    for (let i = 0, at = ((y + j) * w + x) * 3; i < SIZE; i++, k++, at += 3) {
      for (let c = 0; c < 3; c++) out[c * SIZE * SIZE + k] = rgb[at + c] / 255;
    }
  }
  return out;
}

/** Check every view with `run` (input => probability) and average them the way the app does. */
export async function check(rgba, w, h, run) {
  const picture = prepare(rgba, w, h), seen = [];
  for (const v of views(picture.h, picture.w)) {
    const real = v.w === picture.w && v.h === picture.h;
    const rgb = real ? picture.rgb : resize(picture.rgb, picture.w, picture.h, v.w, v.h);
    const p = await run(cropInput({ rgb, w: v.w }, [v.y, v.x]));
    // Where it lies, as parts of the picture's width and height.
    seen.push({ p, left: v.x / v.w, top: v.y / v.h, width: SIZE / v.w, height: SIZE / v.h, small: !real });
  }
  const logits = seen.map(({ p }) => Math.min(1 - 1e-4, Math.max(1e-4, p))).map((p) => Math.log(p / (1 - p)));
  const mean = logits.reduce((a, b) => a + b, 0) / logits.length;
  return { p: 1 / (1 + Math.exp(-mean)), views: seen };
}
