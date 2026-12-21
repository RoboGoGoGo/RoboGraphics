// Build-time only. Execute the checked-out geometry code, never scripts from a replay.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const [viewer, work] = process.argv.slice(2);
const read = (root, file) => fs.readFileSync(path.join(root, file), "utf8");
const names = JSON.parse(read(work, "names.json"));
const scripts = [read(work, "models.js"), read(viewer, "water.js"), read(viewer, "graphics.js")];
const Studio = vm.runInNewContext(scripts.join("\n") + "\nStudio", {
  document: {
    getElementById: () => ({ textContent: JSON.stringify({ scenes: names }) }),
    querySelectorAll: () => [],
  },
  localStorage: { getItem: () => null },
});
for (const name of names) {
  const run = JSON.parse(read(work, name + ".json"));
  const view = new Studio.View({ getContext: () => null });
  view.model(run);
  const parts = [], buffers = [];
  for (const p of view.parts) {
    if (p.radius || run.frames[0].vertices?.[p.id]) continue; // Live RoboGraphics surfaces
    const v = view.vertices.subarray(6 * p.start, 6 * (p.start + p.count));
    if (p.count % 3 || !v.every(Number.isFinite)) throw Error(name);
    const {id, signal, motion, count, material, metal, roughness, mid, half} = p;
    parts.push({id, signal, motion, count, material, metal, roughness, mid, half,
                color: p.color.map(x => Math.round(255*x))});
    buffers.push(Buffer.from(v.buffer, v.byteOffset, v.byteLength));
  }
  const [title, category, yaw, pitch] = Studio.catalog[name];
  const {center, half} = view;
  fs.writeFileSync(path.join(work, name + ".lab"),
    Buffer.concat([Buffer.from(JSON.stringify({title, category, yaw, pitch, center, half, parts}) + "\n"),
                   ...buffers]));
}
