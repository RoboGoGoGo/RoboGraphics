"use strict";
const $ = (id) => document.getElementById(id);
const all = (q) => Array.from(document.querySelectorAll(q));
const paths = {
  camera: "M3 6h5l2-3h5l2 3h4v14H3zM16 13a4 4 0 1 0-8 0 4 4 0 0 0 8 0",
  chart: "M3 4v16h18M7 15v-4m6 4V6m6 9V9",
  flow: "M3 6h15m-4-4 4 4-4 4M3 12h7m-7 6h18m-4-4 4 4-4 4",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M9 9a3 3 0 1 1 4 3q-1 .5-1 2M12 17h.01",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  image: "M3 4h18v16H3zM3 16l6-6 6 6 3-3 3 3M16 9h.2",
  video: "M2 5h14v14H2zM16 10l6-4v12l-6-4",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0M15 15l6 6",
  cube: "M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10",
  layers: "M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  normal: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 12l5-5M12 12v9M12 12l-9-2",
  play: "M6 4l13 8-13 8z",
  pause: "M6 5h4v14H6zM14 5h4v14h-4z",
  next: "M5 5l10 7L5 19zM19 5v14",
  prev: "M19 5 9 12l10 7zM5 5v14",
  tune: "M3 6h5m4 0h9M3 12h10m4 0h4M3 18h4m4 0h10M8 4h4v4H8zM13 10h4v4h-4zM7 16h4v4H7z",
  reset: "M4 5v6h6M4 11a8 8 0 1 1 2 7",
  loop: "M3 11V9a3 3 0 0 1 3-3h14l-3-3M20 6l-3 3M21 13v2a3 3 0 0 1-3 3H4l3-3M4 18l3 3",
  close: "M5 5l14 14M19 5 5 19",
  expand: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
};
function icon(key) {
  return (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" aria-hidden="true"><path d="' +
    paths[key] +
    '"/></svg>'
  );
}
all("[data-icon]").forEach((el) => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));
let meta,
  items,
  groups,
  playing = false,
  repeat = true,
  rendering = false,
  dirty = false,
  seq = 0,
  objectURL,
  lastParams;
const defaults = {
  shiftX: 0,
  shiftY: 0,
  offsets: "{}",
  zoom: 1,
  yaw: 0,
  pitch: 0,
  exposure: 0,
  angle: 0,
  warm: 0,
  power: 3.2,
  soft: 1.4,
};
const state = {
  ...defaults,
  scene: "warehouse",
  geometry: "detailed",
  channel: "rgb",
  frame: 0,
  size: "standard",
  shot: "overview",
  grid: "0",
  sensor: "ideal",
  variant: -1,
  part: 0,
  finish: "original",
};
const params = () => new URLSearchParams(state).toString();
let hideTimer;
function note(text, ms = 4000) {
  clearTimeout(hideTimer);
  $("notice").textContent = text;
  $("notice").hidden = false;
  if (ms) hideTimer = setTimeout(() => ($("notice").hidden = true), ms);
}
async function get(path, post = false) {
  const res = await fetch("/" + path, post ? { method: "POST", headers: { "X-Studio": "1" } } : {});
  if (!res.ok) throw new Error((await res.text()).slice(0, 280));
  return res;
}
function highlight(sel, attr, val) {
  all(sel).forEach((el) => {
    const on = el.dataset[attr] === val;
    el.classList.toggle("selected", on);
    el.setAttribute("aria-pressed", String(on));
  });
}
function fill(el) {
  el.style.setProperty(
    "--fill",
    (100 * (Number(el.value) - Number(el.min))) / (Number(el.max) - Number(el.min) || 1) + "%",
  );
}
const fields = [
  ["camera", "fov", "Field of view", 12, 110, 1, "°"],
  ["camera", "zoom", "Distance", 0.3, 4, 0.01, "×"],
  ["camera", "shiftX", "Pan right", -50, 50, 1, "%"],
  ["camera", "shiftY", "Pan down", -50, 50, 1, "%"],
  ["camera", "exposure", "Exposure", -3, 3, 0.1, " EV"],
  ["light", "angle", "Direction", -180, 180, 1, "°"],
  ["light", "power", "Intensity", 0, 8, 0.1, ""],
  ["light", "soft", "Softness", 0, 5, 0.1, ""],
  ["light", "warm", "Warmth", -1, 1, 0.05, ""],
];
for (const [group, id, title, min, max, step] of fields) {
  const div = document.createElement("div");
  div.className = "param";
  div.innerHTML =
    '<label for="' +
    id +
    '">' +
    title +
    '<output id="' +
    id +
    'Out"></output></label><input type="range" id="' +
    id +
    '" min="' +
    min +
    '" max="' +
    max +
    '" step="' +
    step +
    '">';
  $(group).append(div);
  $(id).oninput = (e) => {
    state[id] = Number(e.target.value);
    if (group === "light") highlight("[data-light]", "light", "");
    if (group === "camera" && id !== "exposure") highlight("[data-view]", "view", "");
    controls();
    refresh();
  };
}
function controls() {
  for (const [, id, , , , step, unit] of fields) {
    $(id).value = state[id];
    $(id + "Out").textContent = Number(state[id]).toFixed(step === 1 ? 0 : step < 0.1 ? 2 : 1) + unit;
    fill($(id));
  }
}
function timeline() {
  showAction();
  $("scrub").value = state.frame;
  fill($("scrub"));
  $("time").textContent = (state.frame / meta.hz).toFixed(2) + " s";
  $("position").textContent = "Frame " + (state.frame + 1) + " / " + meta.frames;
  $("duration").textContent = ((meta.frames - 1) / meta.hz).toFixed(2) + " s";
}
let pendingPreview;
function refresh() {
  endComparison();
  $("metrics").hidden = true;
  $("pixel").hidden = true;
  if (!meta) return;
  dirty = true;
  if (rendering) return;
  rendering = true;
  view.setAttribute("aria-busy", "true");
  pendingPreview = renderQueue();
}
async function renderQueue() {
  while (dirty && meta) {
    dirty = false;
    const query = params(),
      id = seq;
    try {
      const request = new URLSearchParams(query);
      if (state.grid === "1") request.set("size", "tile");
      const image = await get("preview?" + request);
      const url = URL.createObjectURL(await image.blob());
      const buffer = new Image();
      buffer.src = url;
      await buffer.decode();
      if (id !== seq) {
        URL.revokeObjectURL(url);
        continue;
      }
      $("view").src = url;
      $("view").hidden = false;
      $("loading").hidden = true;
      if (objectURL) URL.revokeObjectURL(objectURL);
      objectURL = url;
      lastParams = query;
      overlay();
    } catch (e) {
      if (id === seq) {
        play(false);
        note(e.message);
        $("loading").hidden = true;
      }
    }
  }
  rendering = false;
  view.setAttribute("aria-busy", "false");
}
function list() {
  const q = $("search").value.trim().toLowerCase();
  $("list").replaceChildren();
  let prev = "",
    n = 0;
  for (const [key, title] of items) {
    const stock = !key.startsWith("physics-");
    if (!q && stock !== (library === "featured")) continue;
    const group = stock ? "Featured" : groups[key] || "RoboPhysics";
    if (![key, title, group].join(" ").toLowerCase().includes(q)) continue;
    if (prev !== group) {
      const g = document.createElement("div");
      g.className = "group";
      g.textContent = group;
      $("list").append(g);
      prev = group;
    }
    const btn = document.createElement("button");
    btn.className = stock ? "scene feature" : "scene replay";
    btn.dataset.scene = key;
    const img = new Image();
    img.alt = "";
    img.loading = "lazy";
    img.src = "/thumb?scene=" + encodeURIComponent(key);
    btn.append(img);
    const label = document.createElement(stock ? "strong" : "span");
    label.textContent = title;
    btn.append(label);
    btn.onclick = () => choose(key);
    $("list").append(btn);
    n++;
  }
  if (!n) $("list").textContent = "No matching scenes";
  $("count").textContent = n;
  highlight("[data-scene]", "scene", state.scene);
}
function reset() {
  if (!meta) return;
  Object.assign(state, defaults, {
    fov: meta.views[state.shot].fov,
    part: 0,
    finish: "original",
    variant: -1,
  });
  $("variant").value = "";
  $("startSeed").value = "";
  pickPart(null);
  highlight("[data-light]", "light", "home");
  cameraInfo();
  controls();
  refresh();
}
function glassTarget(id = 0) {
  $("glass").disabled = !id;
  $("glass").checked = false;
  $("glass").value = id;
  $("glassName").textContent = id ? "Glass on part " + id : "Pick a part for glass";
}
function updateLocation() {
  if (meta) history.replaceState(null, "", "#" + page + "/" + encodeURIComponent(state.scene));
}
async function choose(key, matched = false) {
  glassTarget();
  lastParams = undefined;
  const current = ++seq;
  play(false);
  meta = null;
  state.scene = key;
  if (!matched) {
    state.frame = 0;
    state.geometry = "detailed";
    state.shot = "overview";
  }
  $("view").hidden = true;
  $("tiles").hidden = true;
  endComparison();
  $("summary").textContent = "";
  $("loading").hidden = false;
  $("pixel").hidden = true;
  $("loading").textContent = "Preparing view…";
  highlight("[data-scene]", "scene", key);
  try {
    const data = await (await get("scene?" + new URLSearchParams({scene: key, geometry: state.geometry}))).json();
    if (current !== seq) return;
    meta = data;
    $("geometryControl").hidden = !meta.fitted;
    $("geometry").value = state.geometry;
    sceneInfo();
    $("name").textContent = meta.name;
    $("summary").textContent = meta.source?.grip_n
      ? "SCARA relay transfer · " + meta.source.grip_n + " N closing limit per jaw"
      : meta.instruction;
    $("scrub").max = meta.frames - 1;
    $("parts").textContent = meta.parts.toLocaleString();
    $("triangles").textContent = meta.triangles.toLocaleString();
    $("fps").textContent = meta.hz + " fps";
    for (const id of ["scrub", "prev", "next", "play", "loop", "speed"])
      $(id).disabled = meta.frames === 1;
    document.querySelector("[data-type=clip]").disabled = meta.frames === 1;
    timeline();
    if (matched) {
      pickPart(null);
      refresh();
    } else reset();
    updateLocation();
  } catch (e) {
    if (current === seq) $("loading").textContent = e.message;
  }
}
let start, base, tick;
function step(n) {
  if (!meta) return;
  state.frame = Math.max(0, Math.min(meta.frames - 1, n));
  timeline();
  refresh();
}
function advance(t) {
  if (!playing) return;
  let n = base + Math.floor(((t - start) * meta.hz * Number($("speed").value)) / 1000);
  if (n >= meta.frames && !repeat) {
    play(false);
    step(meta.frames - 1);
    return;
  }
  n %= meta.frames;
  if (state.frame !== n) step(n);
  tick = requestAnimationFrame(advance);
}
function play(on) {
  playing = !!(on && meta && meta.frames > 1);
  cancelAnimationFrame(tick);
  $("play").innerHTML = icon(playing ? "pause" : "play");
  $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
  if (playing) {
    if (state.frame === meta.frames - 1) step(0);
    start = performance.now();
    base = state.frame;
    tick = requestAnimationFrame(advance);
  }
}
$("speed").onchange = () => play(playing);
$("play").onclick = () => play(!playing);
$("loop").onclick = () => $("loop").setAttribute("aria-pressed", String((repeat = !repeat)));
$("prev").onclick = () => {
  play(false);
  step(state.frame - 1);
};
$("next").onclick = () => {
  play(false);
  step(state.frame + 1);
};
$("scrub").oninput = (e) => {
  play(false);
  step(+e.target.value);
};
$("search").oninput = list;
$("sensor").onchange = (e) => {
  state.sensor = e.target.value;
  channels();
  refresh();
};
$("size").onchange = (e) => {
  state.size = e.target.value;
  refresh();
};
$("expand").onclick = () => document.body.classList.toggle("focus");
$("help").onclick = () => $("shortcuts").showModal();
$("close").onclick = () => $("shortcuts").close();
$("reset").onclick = reset;
all("[data-channel]").forEach(
  (el) =>
    (el.onclick = () => {
      state.channel = el.dataset.channel;
      channels();
      refresh();
    }),
);
all("[data-view]").forEach(
  (el) =>
    (el.onclick = () => {
      if (!meta) return;
      const mode = el.dataset.view;
      changeShot({ home: "overview", front: "front", top: "overhead" }[mode]);
      highlight("[data-view]", "view", mode);
    }),
);
all("[data-light]").forEach(
  (el) =>
    (el.onclick = () => {
      const mode = el.dataset.light;
      Object.assign(
        state,
        mode === "home"
          ? { warm: 0, power: 3.2, angle: 0, soft: 1.4 }
          : mode === "warm"
            ? { warm: 0.85, power: 4.3, angle: 42, soft: 2.5 }
            : { warm: -0.95, power: 3.9, angle: -67, soft: 0.8 },
      );
      highlight("[data-light]", "light", mode);
      controls();
      refresh();
    }),
);
const view = $("view");
let drag;
view.onpointerdown = (e) => {
  if (e.button !== 0 || state.grid === "1") return;
  drag = { x: e.clientX, y: e.clientY, yaw: state.yaw, pitch: state.pitch };
  view.setPointerCapture(e.pointerId);
};
view.onpointermove = (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x,
    dy = e.clientY - drag.y;
  if (Math.hypot(dx, dy) < 3 && !drag.moved) return;
  drag.moved = true;
  state.yaw = (drag.yaw - dx * 0.35) % 360;
  state.pitch = Math.max(-85, Math.min(85, drag.pitch + dy * 0.3));
  highlight("[data-view]", "view", "");
  refresh();
};
view.onpointercancel = () => (drag = null);
view.onpointerup = async (e) => {
  if (!drag) return;
  const clicked = !drag.moved;
  drag = null;
  if (!clicked || !meta) return;
  play(false);
  const query = params();
  if (rendering) {
    await pendingPreview;
    if (query !== params() || query !== lastParams) return;
    try {
      await view.decode();
    } catch {
      return;
    }
  }
  if (query !== lastParams) return;
  const rect = view.getBoundingClientRect();
  const scale = Math.min(rect.width / view.naturalWidth, rect.height / view.naturalHeight);
  const x = Math.floor((e.clientX - rect.left - rect.width / 2) / scale + view.naturalWidth / 2);
  const y = Math.floor((e.clientY - rect.top - rect.height / 2) / scale + view.naturalHeight / 2);
  if (x < 0 || y < 0 || x >= view.naturalWidth || y >= view.naturalHeight) return;
  try {
    const v = await (await get("inspect?" + query + "&x=" + x + "&y=" + y)).json();
    if (query !== lastParams || query !== params()) return;
    pickPart(v.depth ? v : null);
    $("pixel").textContent =
      (v.name || "ID " + v.instance) +
      "   ·   " +
      (v.depth ? v.depth.toFixed(4) + " m" : "Background") +
      "   ·   RGB " +
      v.rgb.join(" ");
    $("pixel").hidden = false;
  } catch (e) {
    note(e.message);
  }
};
$("stage").addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    if (!meta || state.grid === "1") return;
    state.zoom = Math.min(4, Math.max(0.3, state.zoom * Math.exp(e.deltaY * 0.001)));
    highlight("[data-view]", "view", "");
    controls();
    refresh();
  },
  { passive: false },
);
$("export").onclick = () => {
  play(false);
  $("downloads").hidden = !$("downloads").hidden;
};
document.addEventListener("click", (e) => {
  if (!e.target.closest("#export,#photoOptions label")) $("downloads").hidden = true;
});
all("[data-type]").forEach(
  (el) =>
    (el.onclick = async () => {
      if (!meta) return;
      const type = el.dataset.type,
        scene = state.scene,
        channel = state.channel,
        frame = state.frame;
      $("downloads").hidden = true;
      $("export").disabled = true;
      note(
        type === "photo"
          ? "Path tracing RGB…"
          : type === "clip"
            ? "Rendering animation…"
            : "Preparing download…",
        0,
      );
      try {
        const query = new URLSearchParams(state);
        if (type === "photo") {
          query.set("samples", $("samples").value);
          if ($("glass").checked) query.set("glass", $("glass").value);
        }
        const data = await get(type + "?" + query);
        const link = document.createElement("a");
        link.href = URL.createObjectURL(await data.blob());
        link.download =
          scene +
          "-" +
          (type === "photo" ? "photo" : channel) +
          "-" +
          frame +
          "." +
          (type === "clip" ? "mp4" : type === "photo" ? "png" : type);
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 60000);
        note("Download ready", 1800);
      } catch (e) {
        note(e.message);
      } finally {
        $("export").disabled = false;
      }
    }),
);
window.addEventListener("keydown", (e) => {
  if (
    document.querySelector("dialog[open]") ||
    e.target.matches("input,select") ||
    e.ctrlKey ||
    e.altKey ||
    e.metaKey
  )
    return;
  const id = { ArrowLeft: "prev", ArrowRight: "next", Space: "play", KeyR: "reset", KeyF: "expand" }[
    e.code
  ];
  if (id) {
    e.preventDefault();
    $(id).click();
  }
  if (/^[1-5]$/.test(e.key)) all("[data-channel]")[Number(e.key) - 1].click();
  if (e.key === "Escape") {
    $("downloads").hidden = true;
    $("pixel").hidden = true;
    document.body.classList.remove("focus");
  }
});
let page = "gallery",
  library = "featured",
  photoURL,
  comparisonId = 0,
  measurements,
  jobTimer;
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const json = async (path, post) => (await get(path, post)).json();
const fmt = (x) => (Number.isFinite(x) ? String(Number(x.toPrecision(4))) : "—");
function pairs(container, rows) {
  container.replaceChildren();
  for (const [k, v] of rows) {
    const a = document.createElement("span"),
      b = document.createElement("output");
    a.textContent = k;
    b.textContent = v;
    container.append(a, b);
  }
}
function showAction() {
  if (!meta) return;
  const a = meta.commands[state.frame];
  $("commands").hidden = !meta.actions.length;
  $("at").textContent = a ? "t = " + (state.frame / meta.hz).toFixed(2) + " s" : "Terminal";
  const n = meta.source?.joints.length || Math.min(6, meta.actions.length);
  const rows = a
    ? meta.actions
        .slice(0, n)
        .map((name, j) => [name.split("[")[0], fmt(a[j]) + " " + (meta.units[j] || "")])
    : [];
  if (a && a.length > n)
    rows.push(["Commands in step", meta.source ? a.length / n + " × " + n : a.length]);
  if (meta.readings) {
    const [height, left, right, lz, rz] = meta.readings[state.frame];
    rows.push(["Crate height", (1000 * height).toFixed(1) + " mm"],
      ["Left pad · X / Z", left.toFixed(2) + " / " + lz.toFixed(2) + " N"],
      ["Right pad · X / Z", right.toFixed(2) + " / " + rz.toFixed(2) + " N"]);
  }
  pairs($("values"), rows);
  $("flowHint").hidden = state.channel !== "flow";
  $("flowHint").textContent =
    state.frame === meta.frames - 1
      ? "Terminal observation · no next frame"
      : "Forward motion · hue shows direction, brightness shows speed. Black marks invalid pixels.";
}
function channels() {
  const disabled = state.sensor === "wide" || meta?.frames === 1;
  document.querySelector("[data-channel=flow]").disabled = disabled;
  if (disabled && state.channel === "flow") {
    state.channel = "rgb";
    note("Flow requires a sequence of rectified views.");
  }
  highlight("[data-channel]", "channel", state.channel);
  showAction();
}
function sceneInfo() {
  $("shot").replaceChildren(...Object.keys(meta.views).map((k) => new Option(cap(k), k)));
  $("taskType").textContent = meta.source
    ? "SCARA · 250 Hz"
    : meta.dynamic
      ? "Dynamic surface"
      : meta.task
        ? "RoboPhysics"
        : "Local model";
  $("outcome").textContent = meta.outcome == null ? "" : meta.outcome ? "Success" : "Failure";
  $("outcome").className = meta.outcome === false ? "missed" : "";
  if (meta.gait) {
    const n = meta.gait.independent_worlds;
    $("taskType").textContent = `${n} world${n === 1 ? "" : "s"} · ${meta.gait.physics_hz / 1000} kHz`;
  }
  $("modeOption").hidden = !meta.physicsProfile;
  $("variationMode").value = "visual";
  document.querySelector("[data-view=top]").hidden = !meta.views.overhead;
  $("paired").checked = false;
  $("goal").textContent = meta.goal || "Inspect this model from multiple cameras.";
  const o = meta.source?.outcome;
  pairs(
    $("evidence"),
    o
      ? [
          ["Grip limit", meta.source.grip_n + " N / jaw"],
          ["Lift", (o.lift_m * 1000).toFixed(1) + " mm"],
          ["Target error", (o.target_error_m * 1000).toFixed(1) + " mm"],
        ]
      : [],
  );
  if (meta.gait?.forward_m != null) pairs($("evidence"), [
    ["Progress", (100 * meta.gait.forward_m).toFixed(1) + " cm"],
    ["Lateral push", meta.gait.push_Ns + " N s"],
    ["Peak tilt", (Math.acos(meta.gait.min_upright) * 180 / Math.PI).toFixed(1) + "°"],
  ]);
  if (meta.source?.cells)
    pairs(
      $("evidence"),
      meta.source.cells.map((cell, i) => [
        "Cell " + (i ? "B" : "A") + " · " + cell.grip_n + " N",
        cell.outcome.passed ? "Passed" : "Missed",
      ]),
    );
  const push = meta.gait?.push_mode;
  if (push) pairs($("evidence"), [
    ["Travel", (100 * meta.gait.travel).toFixed(1) + " cm"],
    ["Crate yaw", meta.gait.yaw.toFixed(1) + "°"],
    ["Impulse L / R", meta.gait.impulse.map(v => v.toFixed(2)).join(" / ") + " N s"],
  ]);
  $("switchTrial").hidden = !o && !push;
  $("switchTrial").textContent = state.scene === "weak" ? "See successful transfer" : "See missed grasp";
  if (push) $("switchTrial").textContent = push === "both" ? "See one dog pushing" : "See both dogs pushing";
  $("openGenerator").disabled = !meta.exportable;
  $("generate").disabled = !meta.exportable || !!jobTimer;
  cameraInfo();
  channels();
  estimate();
}
function cameraInfo() {
  const shot = meta.views[state.shot];
  $("shot").value = state.shot;
  $("mount").textContent = shot.mount ? "Mounted on " + shot.mount : "Fixed camera";
  highlight(
    "[data-view]",
    "view",
    { overview: "home", front: "front", overhead: "top" }[state.shot] || "",
  );
}
function changeShot(k) {
  if (!meta) return;
  const offsets = JSON.parse(state.offsets);
  offsets[state.shot] = Object.fromEntries(
    ["yaw", "pitch", "zoom", "exposure", "shiftX", "shiftY", "fov"].map((field) => [
      field,
      state[field],
    ]),
  );
  state.offsets = JSON.stringify(offsets);
  state.shot = k;
  Object.assign(
    state,
    offsets[k] || {
      yaw: 0,
      pitch: 0,
      zoom: 1,
      shiftX: 0,
      shiftY: 0,
      exposure: 0,
      fov: meta.views[k].fov,
    },
  );
  cameraInfo();
  controls();
  setGrid(false);
}
function setGrid(on) {
  state.grid = on ? "1" : "0";
  $("grid").setAttribute("aria-pressed", String(on));
  $("grid").classList.toggle("selected", on);
  $("hint").textContent = on
    ? "Select a camera to inspect its image"
    : "Drag to orbit   ·   Scroll to zoom   ·   Click to inspect";
  $("tiles").hidden = true;
  $("photoOptions").hidden = !hasPhoto || on;
  refresh();
}
function overlay() {
  if (!meta) return;
  const rect = view.getBoundingClientRect(),
    parent = $("stage").getBoundingClientRect();
  for (const id of ["tiles", "comparison"])
    Object.assign($(id).style, {
      width: rect.width + "px",
      height: rect.height + "px",
      left: rect.left - parent.left - 1 + "px",
      top: rect.top - parent.top - 1 + "px",
    });
  $("tiles").hidden = state.grid !== "1" || view.hidden;
  if (!$("tiles").hidden) {
    $("tiles").replaceChildren();
    for (const k of Object.keys(meta.views)) {
      const btn = document.createElement("button");
      const title = document.createElement("span");
      title.textContent = cap(k);
      btn.append(title);
      btn.onclick = () => changeShot(k);
      $("tiles").append(btn);
    }
  }
}
function section(next) {
  page = next;
  updateLocation();
  document.body.dataset.page = page;
  highlight("[data-page]", "page", page);
  for (const el of all("[data-for]")) el.hidden = !el.dataset.for.split(" ").includes(page);
  $("panelName").textContent = {
    gallery: "Episode",
    cameras: "Camera rig",
    lab: "Rendering",
    data: "Data Generator",
    performance: "Performance",
  }[page];
  $("openGenerator").hidden = page !== "gallery";
  $("cameraGroup").open = page === "cameras";
  $("lighting").open = page === "lab";
  $("controls").scrollTop = 0;
  play(false);
  setGrid(page === "cameras" || (page === "data" && $("bank").value === "1"));
  if (page === "data") return pollJob();
}
function pickPart(v) {
  glassTarget(v?.instance || 0);
  $("finish").disabled = !v;
  $("refract").disabled = !v;
  $("refract").checked = false;
  $("picked").textContent = v
    ? (v.name || "Part " + v.instance) + " · " + v.depth.toFixed(3) + " m"
    : "Click a visible part in the image to change its material.";
  $("finish").value = v && v.instance === state.part ? state.finish : "original";
}
function endComparison() {
  comparisonId++;
  $("comparison").hidden = true;
  if (photoURL) URL.revokeObjectURL(photoURL);
  photoURL = undefined;
}
function save(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}
function applyVariant(v) {
  state.variant = v === "" ? -1 : Math.max(0, Math.min(2147483647, Math.floor(+v)));
  $("variant").value = state.variant < 0 ? "" : state.variant;
  $("startSeed").value = $("variant").value;
  refresh();
}
function estimate() {
  if (!meta) return;
  const live = $("variationMode").value !== "visual";
  $("profileHint").textContent = live
    ? "Runs RoboPhysics on export. The preview shows the original recording."
    : "Reuses recorded motion. Only appearance varies.";
  $("physicsOption").hidden = !live;
  $("pairOption").hidden = !live && !meta.source?.outcome && !meta.gait?.push_mode;
  if ($("pairOption").hidden) $("paired").checked = false;
  $("pairText").textContent = live ? "Include comparison control" : meta.gait?.push_mode ? "Include both push trials" : "Include both grip trials";
  const n = Number($("countVariants").value) * ($("paired").checked ? 2 : 1);
  $("estimate").textContent = meta.exportable
    ? (n * (meta.frames - 1)).toLocaleString() +
      " transitions · " +
      (n * meta.frames * ($("bank").value === "1" ? 4 : 1)).toLocaleString() +
      " images"
    : "This scene has no recorded actions. Select a robot demonstration.";
}
let hasPhoto = false;
function setupPanels(catalog) {
  hasPhoto = catalog.photo;
  $("compare").disabled = !hasPhoto;
  if (!hasPhoto)
    $("photoHelp").textContent =
      "Set ROBOGRAPHICS_BLENDER to a Blender 4.5 executable and restart Studio to compare.";
  new ResizeObserver(overlay).observe($("stage"));
  view.addEventListener("load", overlay);
  all("[data-page]").forEach((el) => (el.onclick = () => section(el.dataset.page)));
  all("[data-go]").forEach((el) => (el.onclick = () => section(el.dataset.go)));
  all("[data-library]").forEach(
    (el) =>
      (el.onclick = () => {
        library = el.dataset.library;
        $("search").value = "";
        highlight("[data-library]", "library", library);
        list();
      }),
  );
  if (!catalog.items.some(([k]) => k.startsWith("physics-"))) $("source").hidden = true;
  $("switchTrial").onclick = () => {
    const alternate = {weak: "warehouse", warehouse: "weak", team_push: "solo_push", solo_push: "team_push"};
    choose(alternate[state.scene], true);
  };
  $("geometry").onchange = (e) => {
    state.geometry = e.target.value;
    state.part = 0;
    state.finish = "original";
    choose(state.scene, true);
  };
  $("shot").onchange = (e) => changeShot(e.target.value);
  $("grid").onclick = () => setGrid(state.grid !== "1");
  const shortLabels = {
    gallery: "Gallery",
    cameras: "Cameras",
    lab: "Lab",
    data: "Data",
    performance: "Speed",
  };
  for (const el of all("[data-page]")) {
    el.setAttribute("aria-label", el.textContent);
    el.dataset.short = shortLabels[el.dataset.page];
  }
  $("finish").onchange = (e) => {
    state.part = Number($("glass").value);
    state.finish = e.target.value;
    refresh();
  };
  $("variant").onchange = (e) => applyVariant(e.target.value);
  $("variations").onclick = () => {
    play(false);
    $("seedGrid").replaceChildren();
    for (let i = 0; i < 6; i++) {
      const seed = (Math.max(0, state.variant) + i) % 2147483648,
        btn = document.createElement("button"),
        img = new Image();
      img.src =
        "/preview?" +
        new URLSearchParams({ ...state, channel: "rgb", variant: seed, size: "thumb", grid: 0 });
      img.alt = "Seed " + seed;
      btn.append(img, document.createTextNode("Seed " + seed));
      btn.onclick = () => {
        applyVariant(seed);
        $("seeds").close();
      };
      $("seedGrid").append(btn);
    }
    $("seeds").showModal();
  };
  all(".dismiss").forEach((el) => (el.onclick = () => el.closest("dialog").close()));
  $("compare").onclick = async () => {
    if (!meta) return;
    play(false);
    state.channel = "rgb";
    channels();
    setGrid(false);
    const id = comparisonId;
    const query = new URLSearchParams(state);
    query.set("samples", $("quality").value);
    if ($("refract").checked) query.set("glass", $("glass").value);
    $("compare").disabled = true;
    note("Rendering the matched Cycles view…", 0);
    try {
      await pendingPreview;
      const data = await (await get("photo?" + query)).blob();
      if (id !== comparisonId) {
        note("View changed. Render again to compare.");
        return;
      }
      photoURL = URL.createObjectURL(data);
      $("photoView").src = photoURL;
      await $("photoView").decode();
      if (id !== comparisonId) return;
      $("comparison").hidden = false;
      overlay();
      note("Drag across the image to compare.", 2400);
    } catch (e) {
      note(e.message);
    } finally {
      $("compare").disabled = false;
    }
  };
  $("split").oninput = (e) => $("comparison").style.setProperty("--split", e.target.value + "%");
  $("quality").onchange = endComparison;
  $("refract").onchange = endComparison;
  $("bank").onchange = () => {
    estimate();
    setGrid($("bank").value === "1");
  };
  $("variationMode").onchange = estimate;
  $("paired").onchange = estimate;
  $("countVariants").oninput = estimate;
  $("intrinsics").onclick = async () => {
    try {
      play(false);
      save(await (await get("calibration?" + params())).blob(), state.scene + "-calibration.json");
    } catch (e) {
      note(e.message);
    }
  };
  $("bench").onclick = async () => {
    play(false);
    $("bench").disabled = true;
    $("metrics").hidden = true;
    const q = params();
    note("Measuring camera capture…", 0);
    try {
      measurements = await json("benchmark?" + q + "&steps=" + $("steps").value);
      if (q !== params()) {
        note("Camera changed during capture. Run again.");
        return;
      }
      const m = measurements,
        t = m.ms;
      $("device").textContent = m.adapter;
      $("rate").textContent = m.fps.toFixed(1) + " views/s";
      const ymax = Math.max(...t);
      $("trace").innerHTML =
        '<path fill="none" stroke="currentColor" stroke-width="2" d="M' +
        t.map((v, i) => [2 + (236 * i) / (t.length - 1), 72 - (66 * v) / ymax].join(",")).join(" L") +
        '"/>';
      pairs($("measurements"), [
        ["Views per step", m.views],
        ["Median", m.p50.toFixed(2) + " ms"],
        ["95th percentile", m.p95.toFixed(2) + " ms"],
        ["Triangles", m.triangles.toLocaleString()],
      ]);
      $("gpuSample").textContent =
        m.gpu
          .map(
            ([name, busy, used, total]) => name + " · " + busy + "% · " + used + " / " + total + " MiB",
          )
          .join(" / ") || "Device telemetry unavailable";
      $("metrics").hidden = false;
      note("Measurement complete", 1400);
      measurements.settings = Object.fromEntries(new URLSearchParams(q));
    } catch (e) {
      note(e.message);
    } finally {
      $("bench").disabled = false;
    }
  };
  $("saveMetrics").onclick = () =>
    save(new Blob([JSON.stringify(measurements, null, 2)]), "capture.json");
  section("gallery");
}

let archives = [],
  browseRows = [],
  record,
  selected = 0,
  loadingId = 0,
  readerTimer,
  frameId = 0;
async function pollJob(data) {
  clearTimeout(jobTimer);
  jobTimer = null;
  try {
    const info = data || (await json("job"));
    archives = info.archives;
    const active = info.status === "running",
      ready = info.status === "ready";
    $("generate").disabled = active || !meta?.exportable;
    $("progress").hidden = $("cancel").hidden = !active;
    $("explore").disabled = !archives.some(Boolean);
    $("downloadDataset").hidden = !ready;
    $("job").textContent = {
      idle: "",
      running: "Rendering " + info.done + " / " + info.total + " observations",
      ready: "Saved " + (info.bytes / 1048576).toFixed(1) + " MiB in runs/studio",
      failed: info.error,
      cancelled: "Export cancelled",
    }[info.status];
    if (active) {
      $("progress").value = info.done / info.total;
      jobTimer = setTimeout(() => pollJob(), 500);
    }
    if (ready) {
      $("downloadDataset").href = "/archive?archive=" + info.archive;
      $("downloadDataset").download = archives[info.archive];
    }
  } catch (e) {
    $("job").textContent = e.message;
  }
}
$("generate").onclick = async () => {
  if (!meta?.exportable) return;
  if (!$("physicsOption").hidden && !$("physicsSeed").reportValidity()) return;
  if (!$("countVariants").reportValidity() || !$("startSeed").reportValidity()) return;
  play(false);
  $("generate").disabled = true;
  const q = new URLSearchParams({
    ...state,
    resolution: $("resolution").value,
    count: $("countVariants").value,
    variationMode: $("variationMode").value,
    physicsSeed: $("physicsOption").hidden ? 0 : $("physicsSeed").value,
    variant: $("startSeed").value || -1,
    paired: $("paired").checked ? 1 : 0,
    allViews: $("bank").value,
  });
  try {
    await pollJob(await json("generate?" + q, true));
  } catch (e) {
    note(e.message);
    $("generate").disabled = false;
  }
};
$("cancel").onclick = async () => {
  try {
    await pollJob(await json("cancel", true));
  } catch (e) {
    note(e.message);
  }
};
function stopReader() {
  clearTimeout(readerTimer);
  readerTimer = null;
  $("replay").textContent = "Play";
}
function browserError(e) {
  $("browseError").textContent = e.message;
  stopReader();
}
function fileQuery() {
  return "archive=" + $("archive").value + "&episode=" + selected;
}
async function loadFrame() {
  if (!record) return;
  const i = Number($("frame").value),
    a = record.commands[i],
    id = ++frameId;
  fill($("frame"));
  $("stamp").textContent = record.times[i].toFixed(3) + " s · " + (i + 1) + " / " + record.times.length;
  $("actionLabel").textContent = a
    ? "Action after this observation · " + a.length + " values"
    : "Terminal observation · no next action";
  pairs(
    $("actionRows"),
    a ? record.actions.map((n, j) => [n, fmt(a[j]) + " " + (record.units[j] || "")]) : [],
  );
  pairs($("evalRows"), [
    ["Previous reward", i ? fmt(record.reward[i - 1]) : "—"],
    ...record.names.map((name, j) => [name, fmt(record.states[i][j])]),
  ]);
  if (!a && $("stream").value === "flow") {
    $("recorded").hidden = true;
    $("browseError").textContent = "The last observation has no outgoing motion.";
    return;
  }
  $("browseError").textContent = "";
  const url = "/sample?" + fileQuery() + "&frame=" + i + "&channel=" + $("stream").value;
  const img = new Image();
  img.src = url;
  try {
    await img.decode();
    if (id === frameId) {
      $("recorded").src = url;
      $("recorded").hidden = false;
    }
  } catch {
    if (id === frameId) browserError(new Error("Could not read this observation."));
  }
}
async function selectEpisode(i, frame = 0) {
  stopReader();
  const id = ++loadingId;
  selected = i;
  frameId++;
  record = null;
  $("recorded").hidden = true;
  $("sample").hidden = false;
  $("browseError").textContent = "";
  highlight("[data-record]", "record", String(i));
  const row = browseRows[i];
  $("instruction").textContent = row.instruction;
  const twin = browseRows.findIndex(
    (r, j) =>
      j !== i && r.pair === row.pair && r.start_group === row.start_group && r.trial !== row.trial,
  );
  $("pair").hidden = twin < 0;
  $("pair").onclick = () => {
    $("resultFilter").value = "";
    fillRows(false);
    selectEpisode(twin, Number($("frame").value));
  };
  try {
    const data = await json("sample?" + fileQuery() + "&channel=telemetry");
    if (id !== loadingId) return;
    record = data;
    $("stream").querySelector("[value=flow]").disabled = !data.flow;
    if (!data.flow && $("stream").value === "flow") $("stream").value = "rgb";
    $("viewLabels").textContent =
      data.views.map(cap).join(" · ") +
      (row.variation_mode ? " · " + row.variation_mode + " · physics seed " + row.physics_seed : "");
    $("frame").max = row.steps;
    $("frame").value = Math.min(row.steps, frame);
    await loadFrame();
  } catch (e) {
    if (id === loadingId) browserError(e);
  }
}
function fillRows(select = true) {
  stopReader();
  $("episodes").replaceChildren();
  const visible = [];
  let total = 0;
  for (const [i, row] of browseRows.entries()) {
    if ($("taskFilter").value && row.task !== $("taskFilter").value) continue;
    if ($("resultFilter").value && String(row.final_success) !== $("resultFilter").value) continue;
    visible.push(i);
    total += row.steps;
    const b = document.createElement("button");
    b.dataset.record = i;
    const score = row.final_success == null ? "Unscored" : row.final_success ? "Success" : "Failure";
    const name = document.createElement("strong");
    name.textContent = i + 1 + " · " + row.task;
    const desc = document.createElement("span");
    desc.textContent =
      row.trial + " · " + score + (row.variation_mode ? " · seed " + row.physics_seed : "");
    b.append(name, desc);
    b.onclick = () => selectEpisode(i);
    $("episodes").append(b);
  }
  $("totals").textContent =
    visible.length +
    (visible.length === 1 ? " episode · " : " episodes · ") +
    total.toLocaleString() +
    (total === 1 ? " transition" : " transitions");
  if (select) {
    if (visible.length) selectEpisode(visible[0]);
    else {
      $("sample").hidden = true;
      loadingId++;
    }
  }
}
async function loadArchive() {
  stopReader();
  const id = ++loadingId;
  $("browseError").textContent = "";
  $("recorded").hidden = true;
  $("zip").href = "/archive?archive=" + $("archive").value;
  $("zip").download = archives[Number($("archive").value)];
  try {
    const data = await json("episodes?archive=" + $("archive").value);
    if (id !== loadingId) return;
    browseRows = data.episodes;
    $("taskFilter").replaceChildren(
      new Option("All tasks", ""),
      ...Array.from(new Set(browseRows.map((r) => r.task))).map((k) => new Option(k, k)),
    );
    $("resultFilter").value = "";
    fillRows();
  } catch (e) {
    browserError(e);
  }
}
function openArchive(index) {
  play(false);
  $("browser").showModal();
  $("archive").replaceChildren(...archives.flatMap((a, i) => (a ? [new Option(a, i)] : [])));
  if (index != null) $("archive").value = String(index);
  else if (!$("downloadDataset").hidden)
    $("archive").value = new URL($("downloadDataset").href).searchParams.get("archive");
  loadArchive();
}
$("explore").onclick = () => openArchive();
$("archive").onchange = loadArchive;
$("taskFilter").onchange = $("resultFilter").onchange = () => fillRows();
$("frame").oninput = $("stream").onchange = () => {
  stopReader();
  loadFrame();
};
$("browser").onclose = () => {
  stopReader();
  loadingId++;
  frameId++;
};
$("replay").onclick = () => {
  if (readerTimer) {
    stopReader();
    return;
  }
  if (!record) return;
  if (+$("frame").value === +$("frame").max) $("frame").value = 0;
  $("replay").textContent = "Pause";
  async function tick() {
    await loadFrame();
    if (!readerTimer) return;
    if (+$("frame").value >= +$("frame").max) {
      stopReader();
      return;
    }
    $("frame").value = +$("frame").value + 1;
    readerTimer = setTimeout(tick, Math.max(40, 1000 / browseRows[selected].hz));
  }
  readerTimer = setTimeout(tick, 0);
};

(async () => {
  try {
    const catalog = await (await get("catalog")).json();
    setupPanels(catalog);
    $("photoOptions").hidden = !catalog.photo;
    // Older background servers can serve the updated UI without scene categories.
    groups = catalog.groups ?? {};
    items = catalog.items.sort(([a], [b]) =>
      (groups[a] || "").localeCompare(groups[b] || "")
    );
    $("adapter").textContent = catalog.adapter.replace(" (Vulkan)", "");
    const navigate = async () => {
      const [tab, key, zip] = location.hash.slice(1).split("/").map(decodeURIComponent);
      const scene = items.some(([k]) => k === key) ? key : "warehouse";
      library = scene.startsWith("physics-") ? "physics" : "featured";
      $("search").value = "";
      highlight("[data-library]", "library", library);
      list();
      await choose(scene);
      if (!meta || state.scene !== scene) return;
      await section(all("[data-page]").some((el) => el.dataset.page === tab) ? tab : "gallery");
      if (page === "data" && zip) {
        const index = archives.indexOf(zip);
        if (index >= 0) openArchive(index);
        else note("That archive is unavailable. Generate a ZIP or choose another saved episode.");
      }
    };
    window.addEventListener("hashchange", navigate);
    await navigate();
  } catch (e) {
    $("loading").textContent = e.message;
  }
})();
