// Render scene.js in headless Chromium on the GPU.
//   node render.mjs --stills 100,500,900 out_dir     PNG frames, no captions
//   node render.mjs --video out.mp4                  every frame, captions burnt in
import { chromium } from "playwright-core";
import { spawn } from "node:child_process";
import { createReadStream, existsSync, globSync, mkdirSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url)), [mode, first, second] = process.argv.slice(2);
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json" };
let accept;
const shoot = async (n, type) => accept(n, Buffer.from(await page.evaluate(([k, t]) => window.shoot(k, t), [n, type]), "base64"));
const server = createServer((req, res) => {
  const path = decodeURIComponent(req.url.split("?")[0]);
  const file = join(here, path === "/" ? "index.html" : path);
  if (!file.startsWith(here) || !existsSync(file)) { res.writeHead(404).end(); return; }
  res.writeHead(200, { "Content-Type": TYPES[extname(file)] ?? "application/octet-stream" }); createReadStream(file).pipe(res);
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const executablePath = process.env.CHROME ?? globSync(`${process.env.HOME}/.cache/ms-playwright/chromium-*/chrome-linux*/chrome`).sort().at(-1);
const browser = await chromium.launch({ executablePath, args: ["--headless=new", "--no-sandbox", "--ignore-gpu-blocklist", "--enable-gpu", "--use-angle=vulkan", "--enable-features=Vulkan"] });
const page = await browser.newPage();
page.on("console", (m) => { if (["error", "warning"].includes(m.type())) console.log(m.type(), m.text().slice(0, 600)); });
page.on("pageerror", (e) => console.log("page error", String(e).slice(0, 600)));
await page.goto(`http://127.0.0.1:${server.address().port}/`);
await page.waitForFunction("window.ready", null, { timeout: 180000 });
const total = await page.evaluate("info.frames"), fps = await page.evaluate("info.fps"), start = Date.now();
if (mode === "--stills") {
  mkdirSync(second, { recursive: true });
  accept = (n, data) => writeFileSync(join(second, `${String(n).padStart(5, "0")}.png`), data);
  for (const n of first.split(",").map(Number)) await shoot(n, "image/png");
} else {
  const ffmpeg = spawn(existsSync("/usr/bin/ffmpeg") ? "/usr/bin/ffmpeg" : "ffmpeg", ["-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", String(fps), "-i", "-",
    "-vf", "ass=captions.ass,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "19", "-movflags", "+faststart", resolve(first)], { cwd: join(here, "data"), stdio: ["pipe", "inherit", "inherit"] });
  const closed = new Promise((done) => ffmpeg.on("close", done));
  accept = (n, data) => new Promise((done) => (ffmpeg.stdin.write(data) ? done() : ffmpeg.stdin.once("drain", done)));
  for (let n = 0; n < total; n++) { await shoot(n, "image/jpeg"); if (n % 250 === 0) console.log(n, "/", total, ((Date.now() - start) / 1000).toFixed(0), "s"); }
  ffmpeg.stdin.end();
  if (await closed) throw new Error("ffmpeg failed");
}
console.log("done", ((Date.now() - start) / 1000).toFixed(1), "s");
await browser.close(); server.close();
