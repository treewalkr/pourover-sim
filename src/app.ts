/* UI glue: main loop, kettle control, readouts and the weight chart. */
import { Sim, AutoBrew, v60Scene } from './sim.ts';
import { Sim3D, kernelsReady } from './sim3d.ts';
import { Renderer, type ViewName } from './render.ts';

type AnySim = Sim | Sim3D;
type Scene = ReturnType<typeof v60Scene>;
type Stats = ReturnType<Sim['stats']> | ReturnType<Sim3D['stats']>;
type Detail = 'fast' | 'balanced' | 'fine';
type Pattern = 'circles' | 'still';
interface State {
  model: '3d' | '2d';
  pattern: Pattern;
  view: ViewName;
  speed: number;
  detail: Detail;
  flow: number;
  height: number;
  grind: number;
  dose: number;
  ratio: number;
  temp: number;
  running: boolean;
  mode: 'auto' | 'manual';
}
/** The keys the range sliders and the radio groups write. */
type RangeKey = 'flow' | 'height' | 'temp' | 'grind' | 'dose' | 'ratio';
type SegmentKey = 'view' | 'speed' | 'detail' | 'model' | 'pattern';
/** One point of the weight chart, in grams against seconds. */
interface HistPoint { t: number; poured: number; inServer: number; inDripper: number }
type SeriesKey = 'poured' | 'inServer' | 'inDripper';

declare global {
  interface Window { v60?: { sim: AnySim; state: State; scene: Scene } }
}

/** The page's element with this id; it is an error for the page not to have it. */
function $<T extends HTMLElement = HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} is missing from the page`);
  return el as T;
}
/** A query result the page is known to have. */
function need<T>(v: T | null, what: string): T {
  if (v === null) throw new Error(`${what} is missing from the page`);
  return v;
}
/** The solver is the 3D one. */
const is3D = (s: AnySim): s is Sim3D => s.is3D === true;
const MM = 1e-3;
// Cell size for each grid setting: the model that is the same all the way round, and the 3D one.
const DETAIL: Record<Detail, number> = { fast: 2e-3, balanced: 1.5e-3, fine: 1.2e-3 };
const DETAIL_3D: Record<Detail, number> = { fast: 4e-3, balanced: 3e-3, fine: 2.5e-3 };
const K_FINE = 2.9e-10, K_COARSE = 9.3e-10; // dry-bed permeability, m²; medium sits halfway on a log scale
const SVG = 'http://www.w3.org/2000/svg';

// A circling pour: the recipe spirals out to this radius, and every turn takes this long.
const CIRCLE = { radius: 14 * MM, period: 2 };
const state: State = { model: '3d', pattern: 'circles', view: 'liquid', speed: 1, detail: 'balanced', flow: 6, height: 10, grind: 50, dose: 15, ratio: 15, temp: 93, running: true, mode: 'auto' };
const scene = v60Scene({ dose: state.dose });
const stage = $('stage');
const renderer = new Renderer(stage, scene);
let sim!: AnySim;
let auto: AutoBrew | null = null;
// The spout is held this many centimetres above the surface of the dry bed.
const kettleY = () => scene.bedTop() + state.height * 10 * MM;
const target = { x: scene.kettle.x, y: kettleY() };
let hist: HistPoint[] = [];
let lastStats: Stats | null = null;

const permeability = () => K_FINE * Math.pow(K_COARSE / K_FINE, state.grind / 100);
const grindName = () => ['Fine', 'Medium-fine', 'Medium', 'Medium-coarse', 'Coarse'][Math.min(4, Math.floor(state.grind / 20.01))];

function createSim() {
  const opt = { perm: permeability(), flow: state.flow, kettleTemp: state.temp };
  sim = state.model === '3d' ? new Sim3D(scene, { ...opt, h: DETAIL_3D[state.detail] }) : new Sim(scene, { ...opt, h: DETAIL[state.detail] });
  window.v60 = { sim, state, scene };
}

function clearRun() {
  hist = [];
  lastStats = null;
  histNext = 0;
  statsClock = 0;
  obsTime = 0;
  // Show empty axes straight away instead of a blank box.
  requestAnimationFrame(() => chart.draw(auto ? auto.target() : 0));
}

function startAuto() {
  sim.reset();
  clearRun();
  auto = new AutoBrew(sim, { flow: state.flow, ratio: state.ratio, circle: state.pattern === 'circles' ? CIRCLE : null });
  auto.y = kettleY();
  state.mode = 'auto';
  setRunning(true);
  $('hint').hidden = true;
}

function resetIdle() {
  sim.reset();
  clearRun();
  auto = null;
  state.mode = 'manual';
  sim.pouring = false;
  target.x = scene.kettle.x; target.y = kettleY();
  sim.setKettle(target.x, target.y, 0, 0);
  setRunning(true);
  $('hint').hidden = false;
}

function setRunning(on: boolean): void {
  state.running = on;
  $('pause').textContent = on ? 'Pause' : 'Resume';
  $('pause').setAttribute('aria-pressed', String(!on));
}

// ---- Pouring by hand -------------------------------------------------------
function pointerToScene(e: PointerEvent): void {
  const r = stage.getBoundingClientRect();
  const x = (e.clientX - r.left) / r.width * scene.width;
  target.x = Math.min(Math.max(x, scene.cx - 50 * MM), scene.cx + 50 * MM);
}
stage.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  stage.setPointerCapture(e.pointerId);
  if (state.mode !== 'manual') { state.mode = 'manual'; auto = null; target.x = sim.kx; target.y = sim.ky; }
  pointerToScene(e);
  // A circling pour starts on the side of the axis that was pressed.
  if (is3D(sim) && !(sim.kr > 1e-4)) handAngle = target.x < scene.cx ? Math.PI : 0;
  sim.flow = state.flow;
  sim.pouring = true;
  $('hint').hidden = true;
  setRunning(true);
  e.preventDefault();
});
stage.addEventListener('pointermove', (e) => { if (state.mode === 'manual') pointerToScene(e); });
for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  stage.addEventListener(type, () => { if (state.mode === 'manual') sim.pouring = false; });
}

// ---- Controls --------------------------------------------------------------
$('brew').addEventListener('click', startAuto);
$('pause').addEventListener('click', () => setRunning(!state.running));
$('reset').addEventListener('click', resetIdle);

function bindRange(id: string, key: RangeKey, fmt: () => string, onChange?: () => void): void {
  const el = $<HTMLInputElement>(id), out = $(id + 'Out');
  const apply = () => { state[key] = +el.value; out.textContent = fmt(); if (onChange) onChange(); };
  el.addEventListener('input', apply);
  out.textContent = fmt();
}
bindRange('flow', 'flow', () => state.flow.toFixed(1) + ' g/s', () => { if (auto) auto.flow = state.flow; else sim.flow = state.flow; });
// Sideways the spout follows the pointer; its height is set here, for the recipe and for pouring by hand.
bindRange('height', 'height', () => (state.height === 0 ? 'At the bed' : state.height + ' cm above the bed'), () => {
  target.y = kettleY();
  if (auto) auto.y = target.y;
});
bindRange('temp', 'temp', () => state.temp + ' °C', () => { sim.kettleTemp = state.temp; });
bindRange('grind', 'grind', () => grindName(), () => sim.setPermeability(permeability()));
const ratioText = () => `1 : ${state.ratio} · ${Math.round(state.ratio * state.dose)} g of water`;
bindRange('dose', 'dose', () => state.dose + ' g', () => {
  scene.setDose(state.dose);
  sim.buildBed();
  $('ratioOut').textContent = ratioText();
  if (state.mode === 'auto') startAuto(); else resetIdle();
});
// The recipe pours until it reaches the new total, so this can change mid-brew.
bindRange('ratio', 'ratio', ratioText, () => { if (auto) auto.ratio = state.ratio; });

function bindSegment(name: string, key: SegmentKey, onChange?: () => void): void {
  for (const el of document.querySelectorAll<HTMLInputElement>(`input[name="${name}"]`)) {
    // The radio values are exactly the values of these fields (index.html).
    el.addEventListener('change', () => { if (el.checked) { (state as Record<SegmentKey, string | number>)[key] = isNaN(+el.value) ? el.value : +el.value; if (onChange) onChange(); } });
  }
}
bindSegment('view', 'view', updateScaleLegend);
bindSegment('speed', 'speed');
const rebuild = () => {
  const wasAuto = state.mode === 'auto';
  createSim();
  if (wasAuto) startAuto(); else resetIdle();
};
bindSegment('detail', 'detail', rebuild);
// What the grid settings and the note under the controls say depends on the model.
function updateModelText() {
  const d3 = state.model === '3d', sizes = d3 ? DETAIL_3D : DETAIL;
  // Only the 3D model can tell one side of the dripper from the other.
  for (const el of document.querySelectorAll<HTMLInputElement>('input[name="pattern"]')) el.disabled = !d3;
  $('patternField').classList.toggle('off', !d3);
  for (const el of document.querySelectorAll<HTMLInputElement>('input[name="detail"]')) {
    const label = el.nextElementSibling;
    if (label) label.textContent = sizes[el.value as Detail] * 1000 + ' mm';
  }
  $('modelNote').textContent = d3
    ? 'The whole dripper is solved in 3D, on coarser cells and slower than real time. The picture is a cut through its middle, and the coffee in the server is kept as one pool.'
    : 'The flow is assumed to be the same all the way round the dripper, so a pour held off centre lands on a circle.';
}
bindSegment('model', 'model', () => { updateModelText(); rebuild(); });
bindSegment('pattern', 'pattern', () => { if (auto) auto.circle = state.pattern === 'circles' ? CIRCLE : null; });
updateModelText();

function updateScaleLegend() {
  const el = $('scale');
  const show = state.view !== 'liquid';
  el.hidden = !show;
  if (!show) return;
  const heat = state.view === 'heat';
  $('scaleName').textContent = heat ? 'Temperature' : state.view === 'pressure' ? 'Pressure' : 'Speed';
  $('scaleMin').textContent = heat ? '50' : '0';
  $('scaleMax').textContent = heat ? '95 °C' : state.view === 'pressure' ? '1 kPa' : '1.6 m/s';
  el.classList.toggle('heat', heat);
}

// ---- Weight chart ----------------------------------------------------------
const SERIES: { key: SeriesKey; name: string; css: string }[] = [
  { key: 'poured', name: 'Poured', css: '--series-1' },
  { key: 'inServer', name: 'In server', css: '--series-2' },
  { key: 'inDripper', name: 'Above the grounds', css: '--series-3' },
];
const chart = (() => {
  const wrap = $('chart'), svg = need(wrap.querySelector('svg'), '#chart svg'), tip = need(wrap.querySelector<HTMLElement>('.tip'), '#chart .tip');
  const mk = (tag: string, attrs: Record<string, string | number>, parent?: SVGElement): SVGElement => {
    const el = document.createElementNS(SVG, tag);
    for (const k in attrs) el.setAttribute(k, String(attrs[k]));
    (parent || svg).appendChild(el);
    return el;
  };
  const grid = mk('g', { class: 'grid' });
  const lines = SERIES.map((s) => mk('polyline', { class: 'line', fill: 'none', style: `stroke: var(${s.css})` }));
  const cross = mk('line', { class: 'cross', visibility: 'hidden' });
  const dots = SERIES.map((s) => mk('circle', { class: 'dot', r: 4, style: `fill: var(${s.css})` }));
  const M = { l: 30, r: 12, t: 10, b: 20 };
  const H = 132;
  let W = 300, xmax = 60, ymax = 60, hover = -1;

  const niceStep = (max: number, n: number): number => {
    const raw = max / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
    for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= raw) return m * p;
    return 10 * p;
  };
  const X = (t: number): number => M.l + (t / xmax) * (W - M.l - M.r);
  const Y = (g: number): number => H - M.b - (g / ymax) * (H - M.t - M.b);

  function draw(goal: number): void {
    W = Math.max(200, wrap.clientWidth);
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const tEnd = hist.length ? hist[hist.length - 1].t : 0;
    const xstep = tEnd <= 90 ? 15 : tEnd <= 240 ? 30 : 60;
    xmax = Math.max(60, Math.ceil(tEnd / xstep) * xstep);
    let top = Math.max(10, goal || 0);
    for (const s of hist) if (s.poured > top) top = s.poured;
    const ystep = niceStep(top * 1.02, 3);
    ymax = Math.ceil(top * 1.02 / ystep) * ystep;

    while (grid.firstChild) grid.removeChild(grid.firstChild);
    for (let g = 0; g <= ymax + 1e-9; g += ystep) {
      mk('line', { x1: M.l, x2: W - M.r, y1: Y(g), y2: Y(g), class: g === 0 ? 'axis' : 'rule' }, grid);
      mk('text', { x: M.l - 6, y: Y(g) + 3.5, 'text-anchor': 'end', class: 'tick' }, grid).textContent = g + (g === ymax ? ' g' : '');
    }
    for (let t = 0; t <= xmax + 1e-9; t += xstep) {
      mk('text', { x: X(t), y: H - 5, 'text-anchor': t === 0 ? 'start' : t >= xmax ? 'end' : 'middle', class: 'tick' }, grid).textContent = t + (t >= xmax ? ' s' : '');
    }
    SERIES.forEach((s, i) => {
      let pts = '';
      for (const h of hist) pts += X(h.t).toFixed(1) + ',' + Y(h[s.key]).toFixed(1) + ' ';
      lines[i].setAttribute('points', pts);
      const last = hist[hist.length - 1];
      dots[i].setAttribute('visibility', last ? 'visible' : 'hidden');
      if (last) { dots[i].setAttribute('cx', String(X(last.t))); dots[i].setAttribute('cy', String(Y(last[s.key]))); }
    });
    if (hover >= 0) showTip(Math.min(hover, hist.length - 1));
  }

  function showTip(i: number): void {
    if (i < 0 || !hist.length) { hide(); return; }
    hover = i;
    const h = hist[i], x = X(h.t);
    cross.setAttribute('x1', String(x)); cross.setAttribute('x2', String(x));
    cross.setAttribute('y1', String(M.t)); cross.setAttribute('y2', String(H - M.b));
    cross.setAttribute('visibility', 'visible');
    tip.textContent = '';
    const head = document.createElement('div');
    head.className = 'tip-head'; head.textContent = h.t.toFixed(1) + ' s';
    tip.appendChild(head);
    for (const s of SERIES) {
      const row = document.createElement('div'); row.className = 'tip-row';
      const key = document.createElement('i'); key.style.background = `var(${s.css})`;
      const val = document.createElement('b'); val.textContent = h[s.key].toFixed(1) + ' g';
      const name = document.createElement('span'); name.textContent = s.name;
      row.append(key, val, name); tip.appendChild(row);
    }
    tip.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = Math.min(Math.max(4, x + 10 + tw > W ? x - tw - 10 : x + 10), W - tw - 4) + 'px';
  }
  function hide(): void { hover = -1; cross.setAttribute('visibility', 'hidden'); tip.hidden = true; }
  function nearest(clientX: number): number {
    const r = svg.getBoundingClientRect();
    const t = ((clientX - r.left) / r.width * W - M.l) / (W - M.l - M.r) * xmax;
    let best = -1, bd = Infinity;
    for (let i = 0; i < hist.length; i++) { const d = Math.abs(hist[i].t - t); if (d < bd) { bd = d; best = i; } }
    return best;
  }
  svg.addEventListener('pointermove', (e) => showTip(nearest(e.clientX)));
  svg.addEventListener('pointerleave', hide);
  svg.addEventListener('focus', () => showTip(hist.length - 1));
  svg.addEventListener('blur', hide);
  svg.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    e.preventDefault();
    const step = e.key === 'ArrowLeft' ? -1 : 1;
    showTip(Math.min(hist.length - 1, Math.max(0, (hover < 0 ? hist.length - 1 : hover) + step * 4)));
  });
  return { draw };
})();

// Legend doubles as the live readout; names come first, values carry the weight.
const legendVals = SERIES.map((s) => {
  const li = document.createElement('li');
  const key = document.createElement('i'); key.style.background = `var(${s.css})`;
  const name = document.createElement('span'); name.textContent = s.name;
  const val = document.createElement('b'); val.textContent = '0.0 g';
  li.append(key, name, val);
  $('legend').appendChild(li);
  return val;
});

function updateTable() {
  const body = $('tableBody');
  if (!$<HTMLDetailsElement>('tableWrap').open) return;
  body.textContent = '';
  let next = 0;
  const add = (h: HistPoint): void => {
    const tr = document.createElement('tr');
    for (const v of [h.t.toFixed(0) + ' s', h.poured.toFixed(1), h.inDripper.toFixed(1), h.inServer.toFixed(1)]) {
      const td = document.createElement('td'); td.textContent = v; tr.appendChild(td);
    }
    body.appendChild(tr);
  };
  for (const h of hist) if (h.t >= next) { add(h); next += 5; }
}
$('tableWrap').addEventListener('toggle', updateTable);

// ---- Readouts --------------------------------------------------------------
// Free water in the dripper: what is not sitting in the pores of the bed.
const standing = (s: Stats): number => Math.max(0, s.inDripper - s.inBed);
const fmtClock = (t: number): string => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0');
function updateReadouts(perf: { steps: number; ratio: number }): void {
  const s = lastStats;
  if (!s) return;
  $('clock').textContent = fmtClock(s.time);
  let phase = 'By hand';
  if (!state.running) phase = 'Paused';
  else if (state.mode === 'auto' && auto) phase = auto.label;
  else if (sim.pouring) phase = 'Pouring';
  else if (s.poured === 0) phase = 'Ready';
  else if (standing(s) > 0.3) phase = 'Draw down';
  $('phase').textContent = phase;

  legendVals[0].textContent = s.poured.toFixed(1) + ' g';
  legendVals[1].textContent = s.inServer.toFixed(1) + ' g';
  legendVals[2].textContent = standing(s).toFixed(1) + ' g';

  $('sRatio').textContent = s.poured > 0.5 ? '1 : ' + (s.poured / s.dose).toFixed(1) : '–';
  $('sHeld').textContent = s.held.toFixed(1) + ' g';
  // How much harder the bottom of the bed has become to flow through.
  $('sClog').textContent = s.poured > 0.5 ? '+' + Math.round((s.clog - 1) * 100) + ' %' : '–';
  const cup = s.inServer > 1;
  $('sTds').textContent = cup ? (s.tds * 100).toFixed(2) + ' %' : '–';
  $('sEy').textContent = cup ? (s.ey * 100).toFixed(1) + ' %' : '–';
  const deg = (t: number): string => Number.isFinite(t) ? t.toFixed(0) + ' °C' : '–';
  $('sBrewT').textContent = s.inDripper > 1 ? deg(s.brewTemp) : '–';
  $('sBedT').textContent = deg(s.bedTemp);
  $('sCupT').textContent = cup ? deg(s.cupTemp) : '–';
  let rate = 0;
  if (hist.length > 1) {
    const b = hist[hist.length - 1];
    let a = hist[0];
    for (let i = hist.length - 1; i >= 0; i--) if (b.t - hist[i].t >= 1.5) { a = hist[i]; break; }
    if (b.t > a.t) rate = (b.inServer - a.inServer) / (b.t - a.t);
  }
  $('sDrip').textContent = Math.max(0, rate).toFixed(1) + ' g/s';
  $('perf').textContent = `${s.particles.toLocaleString('en-US')} particle${s.particles === 1 ? '' : 's'} on a ${sim.nx} × ${sim.ny}${is3D(sim) ? ' × ' + sim.nz : ''} grid · ${perf.steps} steps/frame · ${perf.ratio.toFixed(2)}× real time${is3D(sim) && sim.K ? ' · WebAssembly' : ''}`;
}

// ---- Main loop -------------------------------------------------------------
let lastNow = performance.now(), debt = 0, frameMs = 16.7, handAngle = 0;
let histNext = 0, statsClock = 0, uiClock = 0, chartClock = 0, obsTime = 0;
let ratioEma = 1, stepsShown = 0;

function frame(now: number): void {
  requestAnimationFrame(frame);
  const wallMs = Math.min(100, now - lastNow);
  lastNow = now;
  frameMs += (Math.min(wallMs, 40) - frameMs) * 0.1;
  let steps = 0;
  if (state.running) {
    debt = Math.min(debt + wallMs / 1000 * state.speed, 0.06 * state.speed);
    // The 3D model's steps are long; it is given two frames' worth of time so it does not crawl.
    const budget = is3D(sim) ? 30 : Math.min(14, Math.max(5, frameMs * 0.72));
    const t0 = performance.now(), simT0 = sim.time;
    while (debt > 0) {
      const dt = sim.suggestDt();
      if (auto) auto.update(dt);
      else {
        // The spout eases towards the pointer rather than teleporting. Held off centre,
        // the 3D model pours there; the other one pours onto the circle of that radius.
        const ease = 1 - Math.exp(-dt / 0.07);
        const y = sim.ky + (target.y - sim.ky) * ease;
        if (!is3D(sim)) sim.setKettle(sim.kx + (target.x - sim.kx) * ease, y);
        else if (state.pattern === 'circles') {
          // The pointer's distance from the axis is the radius of the circle the spout goes round.
          if (sim.kr > 1e-4) handAngle = Math.atan2(sim.kz, sim.kx - sim.x0);
          if (sim.pouring) handAngle += 2 * Math.PI * dt / CIRCLE.period;
          const r = sim.kr + (Math.abs(target.x - sim.x0) - sim.kr) * ease;
          sim.setKettle(sim.x0 + r * Math.cos(handAngle), y, 0, r * Math.sin(handAngle));
        } else sim.setKettle(sim.kx + (target.x - sim.kx) * ease, y, 0, sim.kz * (1 - ease));
      }
      sim.step(dt);
      debt -= dt; steps++;
      if (sim.time >= histNext) {
        lastStats = sim.stats();
        hist.push({ t: lastStats.time, poured: lastStats.poured, inServer: lastStats.inServer, inDripper: standing(lastStats) });
        if (hist.length > 1600) hist = hist.filter((_, i) => i % 2 === 0);
        histNext = sim.time + (hist.length > 800 ? 0.5 : 0.25);
        if (auto) { auto.observe(lastStats, sim.time - obsTime); }
        obsTime = sim.time;
      }
      if (performance.now() - t0 > budget) { debt = 0; break; }
    }
    const ratio = (sim.time - simT0) / (wallMs / 1000);
    ratioEma += (ratio - ratioEma) * 0.05;
    stepsShown = steps;
  }
  renderer.draw(sim, state);

  uiClock += wallMs; chartClock += wallMs; statsClock += wallMs;
  if (uiClock > 120) {
    uiClock = 0;
    if (!lastStats || statsClock > 400) { lastStats = sim.stats(); statsClock = 0; }
    updateReadouts({ steps: stepsShown, ratio: state.running ? ratioEma : 0 });
  }
  if (chartClock > 300) {
    chartClock = 0;
    chart.draw(auto ? auto.target() : 0);
    updateTable();
  }
}

createSim();
updateScaleLegend();
startAuto();
if (/[?&]idle\b/.test(location.search)) resetIdle();
// Where the browser compiles the WebAssembly loops only in the background, the first 3D
// run starts in JavaScript and is restarted on them as soon as they are ready.
kernelsReady.then((ok: boolean) => { if (ok && is3D(sim) && !sim.K && sim.time < 1) rebuild(); });
requestAnimationFrame(frame);
