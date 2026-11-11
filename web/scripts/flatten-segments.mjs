// Post-build step for the static export (npm run build).
// Next 16 writes per-segment prefetch files nested, e.g.
//   out/stock/tcs/__next.stock/$d$slug/__PAGE__.txt
// but the client router requests the flat name
//   out/stock/tcs/__next.stock.$d$slug.__PAGE__.txt
// A static host has no rewrite for that, so every <Link> prefetch 404s.
// This copies each nested file to its flat name (originals are kept).
import fs from "node:fs";
import path from "node:path";

const OUT = path.resolve(process.argv[2] ?? "out");
let n = 0;

function walk(dir) {
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, e.name);
    if (!e.isDirectory()) continue;
    if (e.name.startsWith("__next.")) flatten(p, dir, e.name);
    else walk(p);
  }
}

function flatten(root, parent, prefix) {
  const stack = [[root, prefix]];
  while (stack.length) {
    const [d, name] = stack.pop();
    for (const e of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, e.name);
      const flat = `${name}.${e.name}`;
      if (e.isDirectory()) stack.push([p, flat]);
      else {
        fs.copyFileSync(p, path.join(parent, flat));
        n++;
      }
    }
  }
}

if (!fs.existsSync(OUT)) {
  console.error(`flatten-segments: ${OUT} not found`);
  process.exit(1);
}
walk(OUT);
console.log(`flatten-segments: wrote ${n} flat segment files`);
