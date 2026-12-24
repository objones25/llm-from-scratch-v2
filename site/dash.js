// A small stand-in for the artifact dashboard runtime, so scripts/health_report.html runs as a static page.
// It offers only what that page uses: dash.data, dash.draw, dash.calc and dash.colors. Datasets are the JSON
// files in data/, listed by data/index.json and written by `python scripts/health_report.py site`.
(function () {
  "use strict";
  const sets = new Map(); // id -> {status, data, meta}
  const draws = new Map(); // id -> fn(el)
  const calcs = new Map(); // id -> {inputs, fn, value}
  let started = false;

  function data(id) {
    if (calcs.has(id)) return calcValue(id);
    return sets.get(id) || { status: "missing", data: [], meta: [] };
  }

  function calcValue(id) {
    const c = calcs.get(id);
    const inputs = c.inputs.map((i) => data(i));
    const bad = inputs.find((d) => d.status !== "ok");
    if (bad) return { status: bad.status, data: null };
    if (c.value === undefined) c.value = c.fn(...inputs.map((d) => d.data));
    return { status: "ok", data: c.value };
  }

  function drawOne(id) {
    const fn = draws.get(id);
    if (!fn) return;
    document.querySelectorAll(`[data-draw="${CSS.escape(id)}"]`).forEach((el) => {
      try {
        fn(el);
      } catch (err) {
        console.error(`drawing ${id} failed`, err);
        el.textContent = "This part failed to draw.";
      }
    });
  }

  function drawAll() {
    draws.forEach((_, id) => drawOne(id));
  }

  window.dash = {
    colors: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => `var(--series-${i})`),
    data,
    draw(id, fn) {
      if (fn) draws.set(id, fn);
      if (started) drawOne(id);
    },
    calc(id, spec) {
      calcs.set(id, { inputs: spec.inputs, fn: spec.fn, value: undefined });
    },
  };

  async function load(id) {
    try {
      const res = await fetch(`data/${encodeURIComponent(id)}.json`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const body = await res.json();
      sets.set(id, { status: "ok", data: body.rows, meta: body.meta });
    } catch (err) {
      console.error(`loading ${id} failed`, err);
      sets.set(id, { status: "error", data: [], meta: [], message: String(err) });
    }
  }

  async function start() {
    const res = await fetch("data/index.json");
    const ids = res.ok ? await res.json() : [];
    ids.forEach((id) => sets.set(id, { status: "loading", data: [], meta: [] }));
    started = true;
    drawAll();
    await Promise.all(ids.map(load));
    calcs.forEach((c) => { c.value = undefined; });
    drawAll();
    document.querySelectorAll(".dash-skeleton").forEach((el) => el.classList.remove("dash-skeleton"));
    // Drawings size themselves from clientWidth, so redraw when the page's width changes.
    let width = document.getElementById("dash-root").clientWidth, timer = null;
    new ResizeObserver(([entry]) => {
      const w = Math.round(entry.contentRect.width);
      if (w === width) return;
      width = w;
      clearTimeout(timer);
      timer = setTimeout(drawAll, 150);
    }).observe(document.getElementById("dash-root"));
    if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
  }

  document.addEventListener("DOMContentLoaded", () => {
    start().catch((err) => console.error("the dashboard failed to start", err));
  });
})();
