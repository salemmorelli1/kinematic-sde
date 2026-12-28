"use strict";
const $ = (s) => document.querySelector(s),
  all = (s) => Array.from(document.querySelectorAll(s));
const { mode, revision } = document.documentElement.dataset,
  pages = mode === "pages";
const brief = {
  outage:
    "The instruments go silent from 100 to 190 seconds. Watch the uncertainty band widen as the mass vibrates.",
  delay:
    "The logger releases a batch at 150 seconds. Earlier readings update the current estimate without rewriting past frames.",
  load: "A preload shifts the mass’s equilibrium at 150 seconds. The independent current meter detects the change.",
  normal:
    "The probe and accelerometer sample at different times. A few readings contain larger errors than usual.",
};
const pct = (x) => (100 * x).toFixed(1) + "%",
  fmt = (x, d = 2) => x.toFixed(d).replace("-", "−"),
  mm = (x) => fmt(x) + "<span>mm</span>";
let run,
  selected = 75,
  request = 0,
  playing = false,
  stamp,
  view = "replay",
  phaseMax;
const cache = new Map();
async function load(key) {
  const route = pages
    ? "./data/" + key + ".json?v=" + revision
    : key === "benchmark"
      ? "./api/benchmark"
      : "./api/runs/" + key;
  if (!cache.has(key))
    cache.set(
      key,
      fetch(route)
        .then((r) => {
          if (!r.ok) throw Error();
          return r.json();
        })
        .catch((e) => {
          cache.delete(key);
          throw e;
        }),
    );
  return cache.get(key);
}
function failed() {
  $("#error").hidden = false;
  $("#error").textContent =
    "Could not load this experiment. Refresh the page to retry.";
}
async function choose(profile) {
  stop();
  const id = ++request;
  run = null;
  $("#workbench").hidden = true;
  $("#waiting").hidden = false;
  $("#waiting").textContent = pages
    ? "Opening the replay…"
    : "Simulating the bench and calibrating 39 trials. The first run can take a moment.";
  $("#error").hidden = true;
  $("#brief").textContent = brief[profile];
  all("[data-profile]").forEach((b) =>
    b.setAttribute("aria-pressed", b.dataset.profile === profile),
  );
  try {
    const data = await load(profile);
    if (id !== request) return;
    run = data;
    const draws = data.frames.flatMap((f) => f.particles);
    phaseMax = [
      Math.ceil(Math.max(...draws.map((p) => Math.abs(p[0])))),
      Math.ceil(2 * Math.max(...draws.map((p) => Math.abs(p[1])))) / 2,
    ];
    $("#cursor").max = run.frames.length - 1;
    $("#waiting").hidden = true;
    $("#workbench").hidden = false;
    $("#parameters").textContent =
      `Seed ${run.seed}  ·  ${run.particles} particles  ·  ${run.frames.length} frames  ·  ${pages ? "Recorded replay" : "Local simulation"}`;
    setFrame(75);
  } catch {
    if (id === request) {
      $("#waiting").hidden = true;
      failed();
    }
  }
}
const svg = (w, h, desc, content) =>
  `<svg width="100%" height="100%" viewBox="0 0 ${w} ${h}" role="img" aria-label="${desc}">${content}</svg>`;
const line = (x1, y1, x2, y2, color, attr = "") =>
  `<line x1="${x1}" x2="${x2}" y1="${y1}" y2="${y2}" stroke="${color}" ${attr}/>`;
const label = (x, y, text, color = "#aac3ce", anchor = "middle") =>
  `<text x="${x}" y="${y}" fill="${color}" text-anchor="${anchor}" font-size="11" font-family="ui-monospace,Consolas,monospace">${text}</text>`;
const dot = (x, y, r, color, attr = "") =>
  `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}" ${attr}/>`;
const path = (d, color, attr = "", width = 2) =>
  `<path d="${d}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linejoin="round" stroke-linecap="round" ${attr}/>`;
const bounds = (w) => [w < 480 ? 36 : 51, w - (w < 480 ? 17 : 27)];
function timeline(f) {
  const node = $("#signal"),
    w = node.clientWidth,
    h = node.clientHeight;
  if (!w || !h) return;
  const [left, right] = bounds(w),
    top = 40,
    bottom = h - 34;
  const a = run.frames,
    band = $("#band").value;
  const probes = a.flatMap((q) =>
    q.readings.filter((m) => m.gauge === "probe"),
  );
  const extent = Math.max(
    3,
    ...a.map((r) =>
      Math.max(
        Math.abs(r.estimate) + r[band],
        Math.abs(r.truth),
        $("#baseline").checked ? Math.abs(r.gaussian) : 0,
      ),
    ),
    $("#dots").checked ? Math.max(...probes.map((m) => Math.abs(m.value))) : 0,
  );
  const limit = Math.ceil(extent / 3) * 3;
  const X = (t) => left + (t / run.horizon) * (right - left),
    Y = (y) => top + ((bottom - top) * (1 - y / limit)) / 2;
  const pts = (list, fn) =>
    list.map((r) => X(r.time).toFixed(2) + " " + Y(fn(r)).toFixed(2)).join("L");
  const curve = (fn, color, attr = "", width = 2) =>
    path("M" + pts(a, fn), color, attr, width);
  let m = `<defs><linearGradient id="shade" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#4ce5c9" stop-opacity=".27"/><stop offset="1" stop-color="#48d5c1" stop-opacity=".14"/></linearGradient><pattern id="stripe" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(32)"><path d="M0 0V7" stroke="#f7ca86" opacity=".14" stroke-width="1.5"/></pattern></defs>`;
  const region = {
    outage: [100, 190, "90 s outage"],
    delay: [130, 150, "Batch"],
    load: [150, 150, "Load step"],
  }[run.profile];
  if (region) {
    const [s, e, txt] = region,
      l = X(s),
      r = X(e);
    if (e > s)
      m += `<rect x="${l}" y="${top}" width="${r - l}" height="${bottom - top}" fill="#fff3c8" opacity=".045"/><rect x="${l}" y="${top}" width="${r - l}" height="${bottom - top}" fill="url(#stripe)"/>`;
    for (const x of new Set([l, r]))
      m += line(
        x,
        top,
        x,
        bottom,
        "#f2c685",
        'stroke-dasharray="4 4" opacity=".62"',
      );
    m += label((l + r) / 2, 23, txt, "#ffda9a");
  }
  for (let k = -3; k <= 3; k++) {
    const v = (k * limit) / 3,
      y = Y(v);
    m +=
      line(left, y, right, y, k ? "#294556" : "#52707e") +
      label(left - 10, y + 4, fmt(v, 0), "#bad0dc", "end");
  }
  for (let s = 0; s <= run.horizon; s += w < 570 ? 80 : 40)
    m +=
      line(X(s), top, X(s), bottom, "#aecdd7", 'opacity=".11"') +
      label(X(s), bottom + 22, s + (s === run.horizon ? "s" : ""));
  m += label(left, 23, "mm", "#d0dee4", "start");
  m += `<path d="M${pts(a, (r) => r.estimate + r[band])}L${pts([...a].reverse(), (r) => r.estimate - r[band])}Z" fill="url(#shade)"/>`;
  for (const sign of [1, -1])
    m += curve(
      (r) => r.estimate + sign * r[band],
      "#64cfbf",
      'opacity=".35"',
      0.9,
    );
  if ($("#dots").checked)
    for (const r of probes)
      m += dot(X(r.time), Y(r.value), 2.6, "#9ed6ff", 'opacity=".78"');
  if ($("#baseline").checked) m += curve((r) => r.gaussian, "#b7acff", "", 1.8);
  if ($("#truth").checked)
    m += curve((r) => r.truth, "#ffd08a", 'stroke-dasharray="5 5"', 1.7);
  m += curve((r) => r.estimate, "#60ead3", "", 2.6);
  const x = X(f.time),
    y = Y(f.estimate);
  m += line(
    x,
    top - 3,
    x,
    bottom,
    "#d2eeef",
    'opacity=".85" stroke-width="1.3"',
  );
  if ($("#truth").checked)
    m += dot(
      x,
      Y(f.truth),
      3.8,
      "#ffd18b",
      'stroke="#152b37" stroke-width="1.4"',
    );
  m +=
    dot(x, y, 10, "#63ffe0", 'opacity=".20"') +
    dot(x, y, 5, "#48d3bc", 'stroke="white" stroke-width="2"');
  node.innerHTML = svg(
    w,
    h,
    "Displacement in millimetres over 320 seconds. Selected time " +
      f.time +
      " seconds.",
    m,
  );
}
function phase(f) {
  const node = $("#phase"),
    w = node.clientWidth,
    h = node.clientHeight;
  const [lim, vl] = phaseMax,
    left = 36,
    right = w - 13,
    top = 13,
    bottom = h - 24;
  const X = (x) => left + ((right - left) * (1 + x / lim)) / 2,
    Y = (y) => top + ((bottom - top) * (1 - y / vl)) / 2;
  let m = `<rect x="${left}" y="${top}" width="${right - left}" height="${bottom - top}" fill="#f8fafc" rx="4"/>`;
  for (let i = -2; i <= 2; i++) {
    const u = (i * lim) / 2,
      v = (i * vl) / 2,
      color = i ? "#e3e9ee" : "#afbfcb";
    m +=
      line(X(u), top, X(u), bottom, color) +
      line(left, Y(v), right, Y(v), color) +
      label(X(u), bottom + 17, String(u), "#607885");
    if (i % 2 === 0)
      m += label(left - 6, Y(v) + 4, String(v), "#607885", "end");
  }
  for (const [p, v] of f.particles)
    m += dot(X(p), Y(v), 3.1, "#7166cf", 'opacity=".60"');
  const x = X(f.estimate),
    y = Y(f.velocity);
  m += `<rect x="${x - 5}" y="${y - 5}" width="10" height="10" fill="#008a77" stroke="white" stroke-width="1.6" transform="rotate(45 ${x} ${y})"/>`;
  node.innerHTML = svg(
    w,
    h,
    "Posterior draws. Horizontal position in mm, vertical velocity in mm per second.",
    m,
  );
}
function current(f) {
  const node = $("#current"),
    w = node.clientWidth,
    h = node.clientHeight;
  const X = (s) => 32 + ((w - 44) * s) / run.horizon,
    Y = (v) => 10 + (h - 23) * (1.75 - v);
  let m = "",
    d = "",
    pen = false;
  for (const a of [1, 1.5])
    m +=
      line(32, Y(a), w - 12, Y(a), "#e0e9ec") +
      label(26, Y(a) + 4, a.toFixed(1), "#557284", "end");
  for (const r of run.frames) {
    if (r.current === null) {
      pen = false;
      continue;
    }
    d += (pen ? "L" : "M") + X(r.time) + " " + Y(r.current);
    pen = true;
    if (r.alarm) m += dot(X(r.time), Y(r.current), 5, "#f3aa4c");
  }
  m +=
    path(d, "#087d75", "", 1.8) +
    line(X(f.time), 5, X(f.time), h - 6, "#637f8a", 'stroke-dasharray="3 3"');
  if (f.current !== null)
    m += dot(
      X(f.time),
      Y(f.current),
      4.5,
      "#00695e",
      'stroke="white" stroke-width="1.6"',
    );
  node.innerHTML = svg(
    w,
    h,
    "Separate current meter, amperes over 320 seconds",
    m,
  );
  $("#change").textContent = f.gap
    ? "No reading"
    : f.alarm
      ? "Change detected"
      : "Stable";
  $("#change").className = "status" + (f.alarm || f.gap ? " warn" : "");
  $("#monitor").textContent = f.gap
    ? "The change detector pauses while the meter is offline."
    : fmt(f.current, 3) +
      " A · " +
      pct(f.change) +
      " probability of a change within the last three readings.";
}
function readings(f) {
  $("#count").textContent = f.count + " at " + f.time.toFixed(1) + " s";
  if (!f.count) {
    $("#packets").innerHTML = f.gap
      ? `<div class="silent"><h3>Waiting for the instruments</h3>Both gauges are offline. The next batch arrives in ${fmt(190 - f.time, 1)} seconds.</div>`
      : '<div class="silent">No new readings. The filter propagates the previous estimate.</div>';
    return;
  }
  $("#packets").innerHTML =
    `<div class="scroll"><table><thead><tr><th>Sensor</th><th>Sampled</th><th>Delay</th><th>Reading</th></tr></thead><tbody>${f.readings
      .map((r) => {
        const probe = r.gauge === "probe";
        return `<tr><td>${probe ? "Probe" : "Accel."}</td><td>${fmt(r.time, 1)} s</td><td>${fmt(f.time - r.time, 1)} s</td><td>${fmt(r.value, 3)} ${probe ? "mm" : "mm/s²"}</td></tr>`;
      })
      .join(
        "",
      )}</tbody></table></div><p>${f.late ? f.late + " late readings · " + f.replayed + " prior frames replayed in one batch." : "All readings arrived at their sampling time."}</p>`;
}
function setFrame(i) {
  if (!run || view !== "replay") return;
  selected = Math.max(0, Math.min(i, run.frames.length - 1));
  const f = run.frames[selected],
    band = $("#band").value;
  $("#time").innerHTML =
    fmt(f.time, 1) + " s <span>/ " + run.horizon + " s</span>";
  $("#cursor").value = selected;
  $("#cursor").setAttribute("aria-valuetext", f.time + " seconds");
  const ratio = (100 * selected) / (run.frames.length - 1);
  $("#cursor").style.background =
    "linear-gradient(90deg, #67ddcc " + ratio + "%, #526e7b " + ratio + "%)";
  $("#prev").disabled = !selected;
  $("#next").disabled = selected === run.frames.length - 1;
  $("#estimate").innerHTML = mm(f.estimate);
  $("#spread").innerHTML = "±" + mm(f[band]);
  $("#condition").textContent = f.gap
    ? "Sensors offline"
    : f.late
      ? "Batch replay"
      : f.alarm
        ? "Load shift"
        : f.count
          ? "Receiving"
          : "Predicting";
  $("#condition").className = "status" + (f.gap || f.alarm ? " warn" : "");
  const inside = Math.abs(f.estimate - f.truth) <= f[band];
  $("#summary").innerHTML =
    `<b>${fmt(f.velocity, 3)} mm/s</b> velocity · <b>${Math.round(f.ess)}</b> effective particles<br>${$("#truth").checked ? "True position " + fmt(f.truth) + " mm is <b>" + (inside ? "inside" : "outside") + "</b> the band." : "Interval from " + fmt(f.estimate - f[band]) + " to " + fmt(f.estimate + f[band]) + " mm."}`;
  timeline(f);
  phase(f);
  current(f);
  readings(f);
}
function download(data, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  a.download = name + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}
async function showBench() {
  const host = $("#bench");
  if (host.querySelector("table")) return;
  host.textContent = "Loading the holdout study…";
  try {
    const data = await load("benchmark"),
      r = data.results;
    const labels = {
      normal: "Normal",
      delay: "Late batches",
      load: "Load change",
      outage: "Outage run",
      gap_only: "Outage window only",
    };
    const table = (title, columns, body) =>
      `<section class="panel results"><h2>${title}</h2><div class="scroll"><table><thead><tr><th>Profile</th>${columns.map((c) => "<th>" + c + "</th>").join("")}</tr></thead><tbody>${Object.entries(
        labels,
      )
        .map(([key, name]) => `<tr><td>${name}</td>${body(r[key])}</tr>`)
        .join("")}</tbody></table></div></section>`;
    const errors = table(
      "Displacement error",
      ["Fixed-step KF", "Variable-step KF", "Particle filter", "Scalar NEES"],
      (row) => {
        const keys = ["fixed_kf", "variable_kf", "rmse"];
        const best = Math.min(...keys.map((k) => row[k].mean));
        return (
          keys
            .map(
              (k) =>
                `<td class="${row[k].mean === best ? "active" : ""}">${fmt(row[k].mean, 3)} mm</td>`,
            )
            .join("") + `<td>${fmt(row.nees.mean)}</td>`
        );
      },
    );
    const coverage = table(
      "How often did the interval contain the true position?",
      [
        "90% Gaussian",
        "90% split",
        "90% adaptive",
        "95% split",
        "90% split width",
      ],
      (row) =>
        ["raw90", "split90", "adaptive90", "split95"]
          .map((k) => `<td>${pct(row[k].mean)}</td>`)
          .join("") + `<td>${fmt(row.split90_width.mean, 3)} mm</td>`,
    );
    host.innerHTML = `<div class="intro"><div><div class="eyebrow">Held-out experiment</div><h1>Benchmark results</h1></div><button id="exportResults">Export results ↓</button></div>
 <p class="lead">${data.trials} paired test runs per scenario · ${data.calibration_runs} separate calibration runs · ${data.particles} particles per estimate</p>
 <div class="cards">
 <article class="panel"><h2>During the 90 s outage</h2><strong>${pct(r.gap_only.split90.mean)}</strong><p>Observed coverage of the 90% split interval while both instruments were silent. It missed the nominal level.</p></article>
 <article class="panel"><h2>Replaying late readings</h2><strong>${fmt(r.delay.paired_gain.mean, 4)} mm</strong><p>Mean error reduction compared with dropping late readings. The paired standard error was ${fmt(r.delay.paired_gain.se, 4)} mm.</p></article>
 <article class="panel"><h2>Load change scenario</h2><strong>${fmt(r.load.variable_kf.mean, 3)} mm</strong><p>The variable-step Kalman filter had lower mean RMSE than the particle filter (${fmt(r.load.rmse.mean, 3)} mm) across this scenario.</p></article>
 </div>${errors}<p class="note">Each error is the mean of per-run RMSE values. Green marks the lowest error in each row. The normalized estimation error squared (NEES) uses displacement alone. Values above one suggest the filter underestimates its error.</p>
 ${coverage}<p class="note">The outage window is a subset of the outage run. Coverage and width are averages across runs. Adaptive calibration uses delayed reference feedback in the simulator. The 90% and 95% labels describe nominal levels.</p>`;
    $("#exportResults").onclick = () => download(data, "kinematic-benchmark");
  } catch {
    host.textContent = "";
    failed();
  }
}
function playSymbol() {
  $("#play").title = playing ? "Pause" : "Play";
  $("#play").setAttribute("aria-label", $("#play").title);
  $("#play").innerHTML =
    `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${playing ? "M6 5h4v14H6zM14 5h4v14h-4z" : "M7 4l13 8-13 8z"}"/></svg>`;
}
function stop() {
  playing = false;
  cancelAnimationFrame(stamp);
  playSymbol();
}
function play() {
  if (!run) return;
  if (selected === run.frames.length - 1) setFrame(0);
  playing = true;
  playSymbol();
  const began = performance.now(),
    at = run.frames[selected].time;
  function step(now) {
    if (!playing) return;
    const t = at + (Number($("#speed").value) * (now - began)) / 1000;
    let i = selected;
    while (i + 1 < run.frames.length && run.frames[i + 1].time <= t) i++;
    if (i !== selected) setFrame(i);
    if (i === run.frames.length - 1) stop();
    else stamp = requestAnimationFrame(step);
  }
  stamp = requestAnimationFrame(step);
}
function tab(name) {
  stop();
  view = name;
  for (const b of all("[data-view]")) {
    const visible = b.dataset.view === name;
    if (visible) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
    $("#" + b.dataset.view).hidden = !visible;
  }
  if (name === "bench") showBench();
  if (name === "replay" && run) setFrame(selected);
  window.scrollTo(0, 0);
}
$("#runtime").textContent = pages
  ? "This site replays frames from the Python package. Run it locally to change the seed or access the WebSocket feed."
  : "The local API computes these frames with PyTorch. Use /docs for the HTTP schema or /ws/outage for a paced replay.";
for (const b of all("[data-view]")) b.onclick = () => tab(b.dataset.view);
for (const b of all("[data-profile]"))
  b.onclick = () => choose(b.dataset.profile);
for (const b of all("[data-jump]"))
  b.onclick = () => {
    tab("replay");
    choose(b.dataset.jump);
  };
$("#play").onclick = () => (playing ? stop() : play());
$("#prev").onclick = () => {
  stop();
  setFrame(selected - 1);
};
$("#next").onclick = () => {
  stop();
  setFrame(selected + 1);
};
$("#cursor").oninput = (e) => {
  stop();
  setFrame(Number(e.target.value));
};
$("#speed").onchange = () => {
  if (playing) {
    stop();
    play();
  }
};
for (const b of all("#band,.legend input"))
  b.onchange = () => setFrame(selected);
$("#download").onclick = () =>
  download(run, "kinematic-" + run.profile + "-" + run.seed);
function selectAt(e) {
  const box = $("#signal").getBoundingClientRect(),
    [left, right] = bounds(box.width);
  const t = ((e.clientX - box.left - left) / (right - left)) * run.horizon;
  stop();
  setFrame(
    run.frames.reduce(
      (i, f, k) =>
        Math.abs(t - f.time) < Math.abs(t - run.frames[i].time) ? k : i,
      0,
    ),
  );
}
$("#signal").onpointerdown = (e) => {
  $("#signal").setPointerCapture(e.pointerId);
  selectAt(e);
};
$("#signal").onpointermove = (e) => {
  if ($("#signal").hasPointerCapture(e.pointerId)) selectAt(e);
};
new ResizeObserver(() => {
  if (view === "replay" && run) setFrame(selected);
}).observe($("#signal"));
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
choose("outage");

function cycleSelect(el, delta) {
  el.selectedIndex =
    (el.selectedIndex + delta + el.options.length) % el.options.length;
  el.dispatchEvent(new Event("change", { bubbles: true }));
}

window.dashboardPad({
  key: "kinematic-sde",
  title: "Kinematic SDE",
  pause: stop,
  tip: "Use X to cycle Replay, Benchmarks and Methods. B returns to Replay.",
  axes: {
    horizontal: "Left → scrub",
    vertical: "Left ↓ slower",
    turn: "Right → scroll tables",
    scroll: "Right ↓ scroll page",
  },
  actions: {
    ok: "Play / pause",
    back: "Pause / return",
    top: "Next workspace",
    left: "Kalman overlay",
    prev: "Previous scenario",
    next: "Next scenario",
    before: "Previous frame",
    after: "Next frame",
    up: "Faster",
    down: "Slower",
    west: "Previous interval",
    east: "Next interval",
    l3: "True position",
    r3: "Probe readings",
  },
  legend: [
    ["ok", "Play / pause"],
    ["prev next", "Scenario"],
    ["before after", "Frame"],
    ["west east", "Interval"],
    ["top", "Workspace"],
    ["settings", "Controls"],
  ],
  frame({ tap, down, dir, rx, ry, dt, repeat }) {
    if (ry) window.scrollBy({ top: ry * dt * 710, behavior: "instant" });
    if (rx)
      for (const scroller of all("#" + view + " .scroll"))
        scroller.scrollLeft += rx * dt * 520;
    if (tap("back")) return view === "replay" ? stop() : tab("replay");
    if (tap("top")) {
      const tabs = all("[data-view]");
      const i = tabs.findIndex((b) => b.dataset.view === view);
      return tabs[(i + 1) % tabs.length].click();
    }
    if (view !== "replay") return;
    if (tap("prev") || tap("next")) {
      const profiles = all("[data-profile]");
      const i = profiles.findIndex(
        (b) => b.getAttribute("aria-pressed") === "true",
      );
      profiles[
        (i + (tap("prev") ? -1 : 1) + profiles.length) % profiles.length
      ].click();
      window.scrollTo(0, 0);
      return;
    }
    if (!run) return;
    if (tap("ok")) $("#play").click();
    if (tap("left")) $("#baseline").click();
    if (tap("l3")) $("#truth").click();
    if (tap("r3")) $("#dots").click();
    if (tap("west") || tap("east"))
      cycleSelect($("#band"), tap("west") ? -1 : 1);
    // Distinguish D-pad interval buttons from the stick, which scrubs time.
    if (down("west") || down("east")) dir = "";
    if (!repeat(dir, dir === "up" || dir === "down" ? 290 : 85)) return;
    if (dir === "up" || dir === "down") {
      const speed = $("#speed"),
        delta = dir === "up" ? 1 : -1;
      if (speed.options[speed.selectedIndex + delta]) cycleSelect(speed, delta);
    } else {
      stop();
      setFrame(selected + (dir === "before" || dir === "west" ? -1 : 1));
    }
  },
});
