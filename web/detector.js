// Prepares a picture for the network exactly as app/src/classifier.rs does, so both give the same answer.
export const SIZE = 224;
const MAX_SHORT = 768; // the largest scale seen in training
const MOST = 5;

/** Crop corners [y, x] covering an h x w picture. Mirrors `crop_grid` in training/train.py. */
export function cropGrid(h, w) {
  const my = h - SIZE, mx = w - SIZE;
  if (Math.min(h, w) * 2 >= SIZE * 3) {
    return [[my >> 1, mx >> 1], [0, 0], [0, mx], [my, 0], [my, mx]];
  }
  const n = Math.min(MOST, Math.max(1, Math.round(Math.max(h, w) / SIZE)));
  return Array.from({ length: n }, (_, i) => {
    const a = n > 1 ? i / (n - 1) : 0.5;
    return [Math.trunc(my * (h > w ? a : 0.5)), Math.trunc(mx * (w >= h ? a : 0.5))];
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

/** Check every crop with `run` (input => probability) and average them the way the app does. */
export async function check(rgba, w, h, run) {
  const picture = prepare(rgba, w, h), crops = [];
  for (const at of cropGrid(picture.h, picture.w)) {
    crops.push({ y: at[0], x: at[1], p: await run(cropInput(picture, at)) });
  }
  const logits = crops.map(({ p }) => Math.min(1 - 1e-4, Math.max(1e-4, p))).map((p) => Math.log(p / (1 - p)));
  const mean = logits.reduce((a, b) => a + b, 0) / logits.length;
  return { p: 1 / (1 + Math.exp(-mean)), crops, w: picture.w, h: picture.h };
}
