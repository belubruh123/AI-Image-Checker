// Renders realistic pages with known image positions and scores the image finder.
// node tests/pages.js IMAGE_DIR WORK_DIR PROGRAM
const { chromium } = require('playwright');
const { execFileSync } = require('child_process');
const fs = require('fs'), path = require('path');
const [dir, work, program] = process.argv.slice(2, 5).map((p) => path.resolve(p));
const only = process.argv.slice(5);
const files = fs.readdirSync(dir).filter((f) => /\.jpe?g$/.test(f)).sort();
let seed = 7;
const rnd = (n) => (seed = (seed * 48271) % 2147483647) % n;
const pic = () => 'file://' + path.join(dir, files[rnd(files.length)]);
const words = 'the report says new images from several cameras show how a small change in light can alter what people remember about an event and why it matters'.split(' ');
const text = (n) => Array.from({ length: n }, () => words[rnd(words.length)]).join(' ');
const img = (css) => `<img src="${pic()}" style="object-fit:cover;${css}">`;
const shell = (dark, body) => `<body style="margin:0;font:16px/1.5 sans-serif;background:${dark ? '#0f0f0f' : '#fff'};color:${dark ? '#eee' : '#222'}">
<div style="height:56px;border-bottom:1px solid #8884;padding:16px;box-sizing:border-box"><b>Example</b> &nbsp; Home &nbsp; News &nbsp; Photos &nbsp; <input value="search"> <button>Go</button></div>${body}</body>`;
const layouts = {
  article: (d) => shell(d, `<div style="max-width:760px;margin:24px auto"><h1>${text(8)}</h1>${img('width:760px;height:430px')}<p>${text(90)}</p><p>${text(80)}</p></div>`),
  grid: (d) => shell(d, `<div style="display:grid;grid-template-columns:repeat(5,1fr);gap:${[4, 8, 16][rnd(3)]}px;padding:16px">${Array.from({ length: 15 }, () => `<div>${img('width:100%;height:220px;display:block')}<div>${text(7)}</div></div>`).join('')}</div>`),
  video: (d) => shell(d, `<div style="display:flex;gap:24px;padding:24px"><div>${img('width:1180px;height:664px;border-radius:12px')}<h2>${text(9)}</h2><p>${text(40)}</p></div><div>${Array.from({ length: 7 }, () => `<div style="display:flex;gap:8px;margin-bottom:10px">${img('width:236px;height:132px;border-radius:8px')}<div style="width:240px">${text(14)}</div></div>`).join('')}</div></div>`),
  feed: (d) => shell(d, `<div style="width:600px;margin:auto;border:1px solid #8884">${[0, 1].map(() => `<div style="padding:12px"><b>user</b><p>${text(25)}</p>${img('width:576px;height:340px;border-radius:16px')}</div>`).join('')}</div>`),
  textonly: (d) => shell(d, `<div style="columns:3;padding:24px">${Array.from({ length: 14 }, () => `<h3>${text(5)}</h3><p>${text(70)}</p>`).join('')}</div>`),
  code: (d) => shell(d, `<pre style="padding:24px;font-size:13px">${Array.from({ length: 50 }, (_, i) => `<span style="color:#888">${i}</span> <span style="color:#c5a">${words[rnd(20)]}</span> <span style="color:#3a8">"${text(4)}"</span> = ${text(3)};`).join('\n')}</pre>`),
};
const iou = (a, b) => {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x), h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  const i = Math.max(0, w) * Math.max(0, h);
  return i / (a.w * a.h + b.w * b.h - i);
};
(async () => {
  fs.mkdirSync(work, { recursive: true });
  const browser = await chromium.launch({ args: ['--allow-file-access-from-files'] });
  const total = { want: 0, hit: 0, extra: 0 };
  for (const [name, make] of Object.entries(layouts).filter(([n]) => !only.length || only.includes(n))) {
    const t = { want: 0, hit: 0, extra: 0 };
    for (let n = 0; n < 6; n++) {
      const scale = n % 3 === 2 ? 1.25 : 1;
      const page = await browser.newPage({ viewport: { width: 1536, height: 864 }, deviceScaleFactor: scale });
      const base = path.join(work, `${name}-${n}`);
      fs.writeFileSync(base + '.html', make(n % 2 === 1));
      await page.goto('file://' + base + '.html', { waitUntil: 'load' });
      await page.screenshot({ path: base + '.png' });
      const want = (await page.$$eval('img', (e) => e.map((i) => { const r = i.getBoundingClientRect(); const y = Math.min(r.bottom, innerHeight); return { x: r.left, y: r.top, w: r.width, h: y - r.top }; })))
        .map((r) => ({ x: r.x * scale, y: r.y * scale, w: r.w * scale, h: r.h * scale })).filter((r) => Math.min(r.w, r.h) >= 128);
      await page.close();
      const got = execFileSync(program, ['--regions', base + '.png']).toString().trim().split('\n').filter(Boolean).map((l) => JSON.parse(l));
      const hit = want.filter((w) => got.some((g) => iou(w, g) >= 0.75)).length;
      t.want += want.length; t.hit += hit; t.extra += got.filter((g) => !want.some((w) => iou(w, g) >= 0.75)).length;
      if (process.env.VERBOSE) for (const w of want) { const b = Math.max(0, ...got.map((g) => iou(w, g))); if (b < 0.75) console.log('  miss', name, n, JSON.stringify(w), 'best IoU', b.toFixed(2)); }
    }
    for (const k in total) total[k] += t[k];
    console.log(`${name.padEnd(9)} found ${t.hit}/${t.want}, wrong boxes ${t.extra}`);
  }
  await browser.close();
  console.log(`total     found ${total.hit}/${total.want} (${(100 * total.hit / total.want).toFixed(1)}%), wrong boxes ${total.extra}`);
})();
