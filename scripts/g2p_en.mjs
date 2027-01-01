// Phonemes of every line of a text file, as the web page makes them: node scripts/g2p_en.mjs UCCHARAN_DIR TEXT OUT.json
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
const [dir, text, out] = process.argv.slice(2), d = resolve(dir);
const u = await import(`${d}/index.js`);
await u.init({ wasm: readFileSync(`${d}/dist/uccharan_wasm_bg.wasm`) });
await u.loadLanguage("en-us");
await u.loadKokoro("en-us");
const lines = readFileSync(text, "utf8").split("\n");
writeFileSync(out, JSON.stringify(lines.map((x) => (x.trim() ? u.phonemizeSync(x, { lang: "en-us", profile: "kokoro" }) : ""))));
