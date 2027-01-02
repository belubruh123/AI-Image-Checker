import { SIZE } from "./detector.js";

const $ = (id) => document.getElementById(id);
const worker = new Worker("./worker.js", { type: "module" });
const LARGEST = 16e6; // pixels; phones refuse larger canvases
let latest = 0;

const tone = (p) => (p >= 0.65 ? "ai" : p <= 0.35 ? "real" : "unsure"); // the same limits as the desktop app
const WORDS = { ai: "Probably AI-generated", real: "Probably real", unsure: "Not sure" };
const percent = (p) => `${Math.round(p * 100)}%`;
const mb = (n) => (n / 1e6).toFixed(0);

function say(word, text, color = "") {
  $("word").textContent = word;
  $("chance").textContent = text;
  $("reading").style.setProperty("--tone", color ? `var(--${color})` : "inherit");
  $("scale").hidden = true;
  $("detail").textContent = "";
}

async function open(file) {
  if (!file) return;
  const id = ++latest;
  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    return say("Can't open this file", "Your browser doesn't know this format. Save it as JPEG or PNG and try again.");
  }
  if (id !== latest) return; // a newer picture was chosen meanwhile
  const f = Math.min(1, Math.sqrt(LARGEST / (bitmap.width * bitmap.height)));
  const canvas = $("picture").querySelector("canvas"), ink = canvas.getContext("2d", { willReadFrequently: true });
  canvas.width = Math.round(bitmap.width * f);
  canvas.height = Math.round(bitmap.height * f);
  ink.fillStyle = "#fff"; // behind transparent pictures
  ink.fillRect(0, 0, canvas.width, canvas.height);
  ink.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  $("areas").replaceChildren();
  $("empty").hidden = true;
  $("picture").hidden = $("again").hidden = false;
  $("stage").classList.add("full");
  say("Checking", $("loading").hidden ? "This takes a moment." : "The result appears as soon as the network has loaded.");
  const { data } = ink.getImageData(0, 0, canvas.width, canvas.height);
  worker.postMessage({ id, rgba: data, w: canvas.width, h: canvas.height }, [data.buffer]);
}

function show({ p, views, ms }) {
  const kind = tone(p), canvas = $("picture").querySelector("canvas");
  say(WORDS[kind], "", kind);
  const number = document.createElement("b");
  number.textContent = percent(p);
  $("chance").replaceChildren(number, " chance that it is AI-generated.");
  $("scale").hidden = false;
  $("marker").style.left = percent(p);
  const seconds = (ms / 1000).toFixed(1);
  $("detail").textContent = views.length > 1 ? `Checked ${views.length} areas, close up and from afar, in ${seconds} s. Each is marked with its own result.`
    : `Checked the whole picture in ${seconds} s.`;
  if (Math.min(canvas.width, canvas.height) < SIZE) {
    $("detail").textContent += " It is very small, so the result is less reliable.";
  }
  $("areas").replaceChildren(...views.map((c) => {
    const box = document.createElement("b"), text = document.createElement("span");
    box.style.cssText = `left:${c.left * 100}%;top:${c.top * 100}%;width:${c.width * 100}%;` +
      `height:${c.height * 100}%;--tone:var(--${tone(c.p)})`;
    box.classList.toggle("afar", c.small);
    text.textContent = percent(c.p);
    box.append(text);
    return box;
  }));
}

worker.onmessage = ({ data }) => {
  if (data.kind === "progress") {
    $("bar").value = data.done / data.total;
    $("amount").textContent = `Loading the network: ${mb(data.done)} of ${mb(data.total)} MB`;
  } else if (data.kind === "ready") {
    $("loading").hidden = true;
  } else if (data.kind === "failed") {
    $("loading").hidden = true;
    say(...(data.why === "missing" ? ["Not ready yet", "The network is still being trained. Come back soon."]
      : ["The network didn't load", `Check your connection and reload the page. (${data.why})`]));
  } else if (data.id === latest) {
    if (data.kind === "result") show(data);
    else if ($("word").textContent === "Checking") say("The check failed", `Reload the page and try again. (${data.why})`);
  }
};

for (const input of document.querySelectorAll("input[type=file]")) {
  input.onchange = () => { open(input.files[0]); input.value = ""; };
}
let inside = 0;
addEventListener("dragenter", (e) => { e.preventDefault(); inside++; document.body.classList.add("over"); });
addEventListener("dragleave", () => { if (--inside <= 0) document.body.classList.remove("over"); });
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault();
  inside = 0;
  document.body.classList.remove("over");
  open(e.dataTransfer.files[0]);
});
addEventListener("paste", (e) => open([...e.clipboardData.files][0]));
