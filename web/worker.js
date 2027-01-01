// Downloads the network once and runs it away from the page, so the page never freezes.
import * as ort from "./ort/ort.wasm.min.mjs";
import { check, SIZE } from "./detector.js";

ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;
ort.env.wasm.numThreads = 1; // threads need special server headers that static hosts do not send

async function download(url) {
  const answer = await fetch(url);
  if (!answer.ok) throw new Error(answer.status === 404 ? "missing" : `the server answered ${answer.status}`);
  const total = +answer.headers.get("content-length"), parts = [];
  let done = 0;
  for (const reader = answer.body.getReader(); ;) {
    const { value, done: end } = await reader.read();
    if (end) break;
    parts.push(value);
    done += value.length;
    postMessage({ kind: "progress", done, total: Math.max(total, done) });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

const ready = download("./model.onnx").then((bytes) => ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] }));
ready.then(() => postMessage({ kind: "ready" }), (e) => postMessage({ kind: "failed", why: e.message }));

onmessage = async ({ data: { id, rgba, w, h } }) => {
  try {
    const session = await ready, start = performance.now();
    const run = async (input) =>
      (await session.run({ rgb: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) })).p_ai.data[0];
    postMessage({ kind: "result", id, ...(await check(rgba, w, h, run)), ms: performance.now() - start });
  } catch (e) {
    postMessage({ kind: "error", id, why: e.message });
  }
};
