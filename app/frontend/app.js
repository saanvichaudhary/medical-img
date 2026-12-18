"use strict";

const $ = (id) => document.getElementById(id);
const GROUPS = { HIGH: "▲", CHECK: "●", LOW: "▼" };
const SHARES = [0.05, 0.1, 0.25, 0.5];
const DECISIONS = { HIGH: "Read first", CHECK: "Needs a closer look", LOW: "Read later" };

// Everything the doctor does lives here and is gone when the page closes.
const state = {
  runs: [], run: "", site: "", defaultThr: 0.8, siteThr: {},
  share: null, result: null, cases: [], selected: null,
  overrides: new Map(), overrideOpen: false, detailsOpen: false,
  live: null, liveCount: 0, curve: null, chart: null,
};

/* ---------- helpers ---------- */

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c !== null));
  return node;
}

const percent = (x) => `${Math.round(x * 100)}%`;
const score = (x) => (x >= 0.995 ? "99%+" : x.toFixed(3));
const siteName = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const thrFor = (site) => state.siteThr[site] ?? state.defaultThr;
const sourcesOf = (run) => state.runs.find((r) => r.name === run).sources;
const overrideKey = (c) => (c.live ? `live/${c.live}` : `${state.run}/${c.id}`);
const overrideOf = (c) => state.overrides.get(overrideKey(c));

async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The server is not answering. Is it still running?");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : "Something went wrong.");
  }
  return body;
}

function showError(error) {
  $("error").textContent = error ? error.message : "";
  $("error").hidden = !error;
}

/* Only the answer to the newest request is used, so a fast slider never goes back. */
function latest(load, show) {
  let newest = 0;
  return async () => {
    const mine = ++newest;
    try {
      const result = await load();
      if (mine !== newest) return;
      showError(null);
      show(result);
    } catch (error) {
      if (mine === newest) showError(error);
    }
  };
}

function fillSelect(select, options, value) {
  select.replaceChildren(...options.map(([v, text]) => el("option", { value: v, textContent: text })));
  select.value = value;
}

/* ---------- queue ---------- */

const refreshQueue = latest(
  () => api("/api/queue", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      run: state.run, site: state.site || null,
      thr: state.defaultThr, site_thr: state.siteThr, share: state.share,
    }),
  }),
  (result) => {
    state.cases = result.cases;
    state.result = result;
    const opening = !state.cases.some((c) => c.id === state.selected);
    if (opening) {
      // Start where the doctor is needed most: the first case the model is unsure of.
      const rows = displayed();
      const first = rows.find((c) => (overrideOf(c) ?? c.group) === "CHECK") ?? rows[0];
      state.selected = first?.id ?? null;
    }
    renderQueue();
    if (opening) $("list").querySelector(".selected")?.scrollIntoView({ block: "center" });
  },
);

/* An overridden case moves to the top of the group the doctor chose. */
function displayed() {
  const rows = [];
  for (const group of Object.keys(GROUPS)) {
    rows.push(...state.cases.filter((c) => overrideOf(c) === group));
    rows.push(...state.cases.filter((c) => !overrideOf(c) && c.group === group));
  }
  return rows;
}

function chip(group) {
  return el("span", { className: `chip ${group}`, textContent: `${GROUPS[group]} ${group}` });
}

function dots(certainty) {
  const meter = el("span", { className: "dots", title: `Certainty ${certainty} of 4` });
  meter.setAttribute("role", "img");
  meter.setAttribute("aria-label", `Certainty ${certainty} of 4`);
  for (let i = 1; i <= 4; i++) meter.append(el("i", { className: i <= certainty ? "on" : "" }));
  return meter;
}

function renderList() {
  const list = $("list");
  list.replaceChildren(...displayed().map((c, i) => {
    const override = overrideOf(c);
    const button = el("button", { type: "button", tabIndex: -1 },
      el("span", { className: "place", textContent: i + 1 }),
      chip(override ?? c.group),
      el("span", { className: "who" },
        el("strong", { textContent: c.id }),
        el("small", { textContent: override ? "Moved by you." : c.reason })),
      dots(c.certainty));
    button.addEventListener("click", () => select(c.id));
    const item = el("li", {}, button);
    if (c.id === state.selected) {
      item.className = "selected";
      item.setAttribute("aria-current", "true");
    }
    return item;
  }));
}

function renderQueue() {
  $("count").textContent = `${state.cases.length} cases`;
  renderList();

  renderImpact();

  const sites = state.site ? [state.site] : sourcesOf(state.run).map((s) => s.name);
  const mixed = new Set(sites.map(thrFor)).size > 1;
  $("thr").value = Math.round(thrFor(sites[0]) * 100);
  $("thr-out").textContent = mixed ? "varies by site" : percent(thrFor(sites[0]));
  $("thr-note").textContent = mixed
    ? `${sites.map((s) => `${siteName(s)} ${percent(thrFor(s))}`).join(", ")}. Cases are grouped using their own site's threshold. Moving the slider sets all of them.`
    : "The reading order follows the TB score. The threshold sets which cases are flagged.";

  renderCase($("queue-case"), state.cases.find((c) => c.id === state.selected));
}

function renderImpact() {
  const { impact, tb_share: own, flagged, accuracy } = state.result;
  fillSelect($("share"), [["", `${percent(own)} (this list)`],
    ...SHARES.map((s) => [s, percent(s)])], state.share ?? "");
  $("share").disabled = impact === null;

  if (impact === null) {
    $("impact").textContent = "There are no true TB cases in this list.";
  } else {
    const share = percent(impact.tb / impact.n);
    const asked = state.share === null ? share : percent(state.share);
    let note = `${impact.tb} TB case${impact.tb === 1 ? "" : "s"} among ${impact.n}.`;
    if (impact.resampled) note += " Average over 200 random picks of the TB cases.";
    else if (asked !== share) note += ` This list has no more TB cases to reach ${asked}.`;
    if (impact.resampled && asked !== share) note += ` ${share} is the closest to ${asked} in a list this short.`;
    $("impact").replaceChildren(`With ${share} TB in the list, true TB cases are read on average `,
      el("strong", { textContent: `${Math.abs(impact.places).toFixed(1)} places ${impact.places < 0 ? "later" : "earlier"}` }),
      " than in arrival order.",
      el("small", { textContent: `${note} Your overrides are not counted.` }));
  }

  $("flagged").replaceChildren(
    el("small", { textContent: "Flagged for a closer look" }),
    el("strong", { textContent: percent(flagged) }), " of the queue (the CHECK cases)");
  $("accuracy").replaceChildren(
    el("small", { textContent: "Model accuracy on the unflagged cases" }),
    el("strong", { textContent: accuracy === null ? "too few to measure" : percent(accuracy) }));
}

function select(id) {
  state.selected = id;
  state.overrideOpen = false;
  renderQueue();
  $("list").querySelector(".selected")?.scrollIntoView({ block: "nearest" });
}

function move(step) {
  const rows = displayed();
  const next = rows[rows.findIndex((c) => c.id === state.selected) + step];
  if (next) select(next.id);
}

/* ---------- case view, shared by Queue and Live ---------- */

function picture(c) {
  const frame = el("div", { className: "picture" });
  const src = c.live ? c.image
    : c.has_image ? `/api/image/${encodeURIComponent(state.run)}/${encodeURIComponent(c.id)}` : null;
  if (!src) {
    frame.className = "no-image";
    frame.textContent = `No image available for ${c.id}`;
    return frame;
  }
  const stack = el("div", { className: "stack" }, el("img", { src, alt: `Chest X-ray, ${c.id}` }));
  frame.append(stack);
  if (c.heatmap) {
    const heat = el("img", { src: c.heatmap, alt: "", className: "heat" });
    stack.append(heat);
    const box = el("input", { type: "checkbox", checked: true });
    box.addEventListener("change", () => { heat.hidden = !box.checked; });
    frame.append(el("label", { className: "toggle" }, box, " Show where the model looked"));
  }
  return frame;
}

function fact(name, value, help, className = "") {
  return el("div", { className }, el("dt", { textContent: name }),
    el("dd", {}, el("strong", { textContent: value }), el("small", { textContent: help })));
}

function facts(c) {
  const list = el("dl", {}, fact("TB score", score(c.score), "0 is unlike TB, 1 is very like TB", "hero"));
  const more = el("dl");
  if (c.mc_std !== null) {
    more.append(fact("Score wobble", `± ${c.mc_std.toFixed(3)}`, "how much it changed over repeat passes"));
  }
  if (c.entropy !== null) {
    more.append(fact("Doubt", percent(c.entropy), "100% means it could go either way"));
  }
  if (c.lung_frac !== null) {
    list.append(fact("Attention on lungs", percent(c.lung_frac), "share of its attention inside the lungs"));
  }
  if (!more.children.length) return [list];
  const section = el("details", { open: state.detailsOpen }, el("summary", { textContent: "Details" }), more);
  section.addEventListener("toggle", () => { state.detailsOpen = section.open; });
  return [list, section];
}

function overridePanel(c, rerender) {
  const current = overrideOf(c);
  const panel = el("div", { className: "override" });
  const main = el("button", { type: "button", className: "main", textContent: "Override (o)" });
  main.setAttribute("aria-expanded", state.overrideOpen);
  main.addEventListener("click", () => toggleOverride(rerender));
  panel.append(main);
  if (current) {
    panel.append(el("p", { textContent: `Your decision: ${DECISIONS[current]}. The model said ${c.group}.` }));
  }
  if (!state.overrideOpen) return panel;

  const decide = (group) => {
    if (group) state.overrides.set(overrideKey(c), group);
    else state.overrides.delete(overrideKey(c));
    state.overrideOpen = false;
    rerender();
    $("list").querySelector(".selected")?.scrollIntoView({ block: "nearest" });
  };
  const choices = el("div", { className: "choices" });
  for (const [group, text] of Object.entries(DECISIONS)) {
    const b = el("button", { type: "button", className: group, textContent: `${GROUPS[group]} ${text}` });
    b.addEventListener("click", () => decide(group));
    choices.append(b);
  }
  if (current) {
    const undo = el("button", { type: "button", textContent: "Undo override" });
    undo.addEventListener("click", () => decide(null));
    choices.append(undo);
  }
  choices.setAttribute("role", "group");
  choices.setAttribute("aria-label", "Move this case to");
  panel.append(el("h3", { textContent: "Move this case to:" }), choices, el("small", { textContent: "Kept only until you close or reload this page." }));
  return panel;
}

function toggleOverride(rerender) {
  state.overrideOpen = !state.overrideOpen;
  rerender();
  document.querySelector(state.overrideOpen
    ? "section:not([hidden]) .choices button" : "section:not([hidden]) .override .main")?.focus();
}

function renderCase(target, c) {
  if (!c) {
    target.replaceChildren();
    return;
  }
  const rerender = c.live ? renderLive : renderQueue;
  target.replaceChildren(
    picture(c),
    el("div", { className: "details" },
      el("h2", { textContent: c.id }),
      c.source ? el("p", { className: "note", textContent: siteName(c.source) }) : null,
      el("p", { className: "verdict" }, chip(overrideOf(c) ?? c.group), dots(c.certainty)),
      el("p", { textContent: c.reason }),
      ...facts(c),
      c.heatmap || c.live ? null
        : el("p", { className: "note", textContent: "No heat map was saved for this case." }),
      overridePanel(c, rerender)));
}

/* ---------- live ---------- */

function renderLive() {
  $("scope").hidden = !state.live || state.live.in_scope;
  renderCase($("live-case"), state.live);
}

async function openLive() {
  try {
    const status = await api("/api/live");
    $("file").disabled = !status.available;
    $("live-status").textContent = status.available
      ? `Ready: ${status.model}. The first image takes longer while the model loads.`
      : `The live model is not available. ${status.message} The Queue and Sites screens still work.`;
  } catch (error) {
    showError(error);
  }
}

async function upload() {
  const file = $("file").files[0];
  if (!file) return;
  state.live = null;
  state.overrideOpen = false;
  renderLive();
  showError(null);
  $("file").disabled = true;
  $("live-status").textContent = "Looking at the image…";
  try {
    const result = await api(`/api/live?thr=${state.defaultThr}`, {
      method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file,
    });
    state.live = { ...result, live: ++state.liveCount };
    renderLive();
  } catch (error) {
    showError(error);
  }
  $("file").value = "";
  await openLive();
}

/* ---------- sites ---------- */

const refreshSite = latest(
  () => api(`/api/site?${new URLSearchParams({ run: state.run, site: $("site").value })}`),
  (curve) => {
    state.curve = curve;
    renderSite();
  },
);

function renderSite() {
  const { site, n, points, random } = state.curve;
  const thr = thrFor(site);
  $("site-thr").value = Math.round(thr * 100);
  $("site-thr-out").textContent = percent(thr);

  const now = points.find((p) => Math.abs(p.thr - thr) < 0.001);
  const checks = n - now.answered;
  $("site-summary").textContent = now.error === null
    ? `At this setting the model sorts ${now.answered} of ${n} cases. That is too few to measure an error rate.`
    : `At this setting the model sorts ${percent(now.coverage)} of cases by itself and gets ${percent(now.error)} of those wrong. It sends ${checks} of ${n} to CHECK.`;
  $("site-note").textContent =
    `Based on ${n} saved cases from ${siteName(site)}.` +
    (n < 50 ? " That is a small number, so the curve is rough: one case changes it visibly." : "");
  drawChart(points.filter((p) => p.error !== null), now, random);
}

function drawChart(points, now, random) {
  if (typeof Chart === "undefined") {
    $("site-note").textContent += " The chart has not loaded. It needs an internet connection.";
    return;
  }
  const xy = (p) => ({ x: p.coverage * 100, y: p.error * 100 });
  const data = [
    points.map(xy),
    [{ x: 0, y: random * 100 }, { x: 100, y: random * 100 }],
    now.error === null ? [] : [xy(now)],
  ];
  if (state.chart) {
    state.chart.data.datasets.forEach((d, i) => { d.data = data[i]; });
    state.chart.update("none");
    return;
  }
  const ink = "#e8ebee";
  Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
  const axis = (text, extra) => ({
    type: "linear", min: 0, grid: { color: "#39424c" },
    ticks: { color: ink, font: { size: 14 }, callback: (v) => `${v}%` },
    title: { display: true, text, color: ink, font: { size: 14 } }, ...extra,
  });
  state.chart = new Chart($("chart"), {
    type: "line",
    data: {
      datasets: [
        { label: "Model picks which cases to check", data: data[0], borderColor: "#56b4e9", borderWidth: 3, pointRadius: 0, pointStyle: "line", order: 2 },
        { label: "Cases to check picked at random (dashed)", data: data[1], borderColor: "#e69f00", borderWidth: 2, borderDash: [8, 6], pointRadius: 0, pointStyle: "line", order: 3 },
        { label: "Current setting", data: data[2], borderColor: "#15191e", backgroundColor: "#ffffff", borderWidth: 2, pointRadius: 10, pointHoverRadius: 11, showLine: false, order: 1 },
      ],
    },
    options: {
      maintainAspectRatio: false, animation: false,
      scales: {
        x: axis("Cases the model sorts by itself", { max: 100 }),
        y: axis("Wrong among those", { suggestedMax: 30 }),
      },
      plugins: {
        legend: { labels: { color: ink, font: { size: 14 }, usePointStyle: true, pointStyleWidth: 36 } },
        tooltip: {
          callbacks: {
            title: () => "",
            label: (c) => `${Math.round(c.parsed.x)}% sorted, ${c.parsed.y.toFixed(1)}% wrong`,
          },
        },
      },
    },
  });
}

/* ---------- navigation and start ---------- */

function show(screen) {
  for (const section of document.querySelectorAll("main > section")) {
    section.hidden = section.id !== screen;
  }
  for (const b of document.querySelectorAll("nav button")) {
    if (b.dataset.screen === screen) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  }
  state.overrideOpen = false;
  document.querySelector(".run").hidden = screen === "live";
  if (screen === "queue") refreshQueue();
  if (screen === "live") openLive();
  if (screen === "sites") refreshSite();
}

function setRun(run) {
  state.run = run;
  state.site = "";
  state.selected = null;
  const sources = sourcesOf(run);
  const options = sources.map((s) => [s.name, `${siteName(s.name)} (${s.n})`]);
  fillSelect($("run"), state.runs.map((r) => [r.name, r.name]), run);
  fillSelect($("site-filter"), [["", "All"], ...options], "");
  const biggest = sources.reduce((a, b) => (b.n > a.n ? b : a));
  fillSelect($("site"), options, biggest.name);
}

function currentScreen() {
  return document.querySelector("main > section:not([hidden])").id;
}

document.querySelector("nav").addEventListener("click", (e) => {
  if (e.target.dataset.screen) show(e.target.dataset.screen);
});
$("run").addEventListener("change", () => { setRun($("run").value); show(currentScreen()); });
$("site-filter").addEventListener("change", () => { state.site = $("site-filter").value; refreshQueue(); });
$("share").addEventListener("change", () => {
  state.share = $("share").value ? Number($("share").value) : null;
  refreshQueue();
});
$("thr").addEventListener("input", () => {
  const thr = Number($("thr").value) / 100;
  if (state.site) {
    state.siteThr[state.site] = thr;
  } else {
    state.defaultThr = thr;
    state.siteThr = {};
  }
  $("thr-out").textContent = percent(thr);
  refreshQueue();
});
$("site").addEventListener("change", refreshSite);
$("site-thr").addEventListener("input", () => {
  if (!state.curve) return;
  state.siteThr[state.curve.site] = Number($("site-thr").value) / 100;
  renderSite();
});
$("file").addEventListener("change", upload);
$("chart-library").addEventListener("load", () => { if (state.curve) renderSite(); });

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.matches("select")) return;
  const screen = currentScreen();
  if (screen === "queue" && e.key === "j") move(1);
  else if (screen === "queue" && e.key === "k") move(-1);
  else if (e.key === "o" && screen === "queue" && state.selected) toggleOverride(renderQueue);
  else if (e.key === "o" && screen === "live" && state.live) toggleOverride(renderLive);
  else return;
  e.preventDefault();
});

(async () => {
  try {
    const info = await api("/api/runs");
    state.runs = info.runs;
    state.defaultThr = info.default_thr;
    const names = info.runs.map((r) => r.name);
    setRun(names.includes(info.default) ? info.default : names[0]);
    show("queue");
  } catch (error) {
    showError(error);
  }
})();
