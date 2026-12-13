/* UI glue: main loop, kettle control, readouts and the weight chart. */
import { Sim, AutoBrew, v60Scene, ROASTS, ROAST_ORDER } from './sim.ts';
import { Sim3D, kernelsReady } from './sim3d.ts';
import { Renderer, type ViewName } from './render.ts';

type AnySim = Sim | Sim3D;
type Scene = ReturnType<typeof v60Scene>;
type Stats = ReturnType<Sim['stats']> | ReturnType<Sim3D['stats']>;
type Detail = 'fast' | 'balanced' | 'fine';
type Pattern = 'circles' | 'still';
/** Stir the bloom, swirl after the bloom, or swirl after the last pour (the last two in 3D only). */
type Agitate = 'none' | 'stir' | 'swirl' | 'spin';
interface State {
  model: '3d' | '2d';
  pattern: Pattern;
  agitate: Agitate;
  view: ViewName;
  speed: number;
  detail: Detail;
  flow: number;
  height: number;
  grind: number;
  dose: number;
  ratio: number;
  temp: number;
  roast: number;
  /** Index into ROAST_ORDER, lightest first. */
  level: number;
  running: boolean;
  mode: 'auto' | 'manual';
}
/** The keys the range sliders and the radio groups write. */
type RangeKey = 'flow' | 'height' | 'temp' | 'grind' | 'dose' | 'ratio' | 'roast' | 'level';
type SegmentKey = 'view' | 'speed' | 'detail' | 'model' | 'pattern' | 'agitate';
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

/** The recipe's intended shape: used for the chart's phase bands and the plan strip. */
interface Plan { total: number; bloom: number; p1: number; p2: number; t1: number; t2: number; t3: number; end: number }
function brewPlan(): Plan {
  const total = state.ratio * state.dose;
  const bloom = Math.min(total, 3 * state.dose);
  const p1 = Math.max(0, total * 0.6 - bloom);
  const p2 = Math.max(0, total * 0.4);
  const t1 = 40, t2 = 75;
  const t3 = t2 + p2 / Math.max(0.5, state.flow);
  return { total, bloom, p1, p2, t1, t2, t3, end: t3 + 25 };
}
const fmtClock = (t: number): string => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0');
const SPEEDS = [0.25, 0.5, 1, 2];
const speedLabel = (v: number): string => v === 0.25 ? '¼×' : v === 0.5 ? '½×' : v + '×';

// A circling pour: the recipe spirals out to this radius, and every turn takes this long.
const CIRCLE = { radius: 14 * MM, period: 2 };
/** Seconds of stirring or swirling. */
const AGITATE_FOR = 3;
/** What the recipe does with the agitation setting. */
const agitation = () => ({
  stir: state.agitate === 'stir' ? AGITATE_FOR : 0,
  swirl: state.model !== '3d' ? null : state.agitate === 'swirl' ? 'bloom' as const : state.agitate === 'spin' ? 'last' as const : null,
  swirlFor: AGITATE_FOR,
});
const state: State = { model: '3d', pattern: 'circles', agitate: 'none', view: 'liquid', speed: 1, detail: 'balanced', flow: 6, height: 10, grind: 50, dose: 15, ratio: 15, temp: 93, roast: 14, level: 3, running: true, mode: 'auto' };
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
/** The previous brew's curve, drawn faintly for comparison. */
let lastRun: { hist: HistPoint[] } | null = null;

const roastLevel = () => ROAST_ORDER[state.level];
/** Set the bed's depth for the dose, at the density of the roast. */
const fitBed = (): void => { scene.setDose(state.dose, ROASTS[roastLevel()].density); };
const permeability = () => K_FINE * Math.pow(K_COARSE / K_FINE, state.grind / 100);
const grindName = () => ['Fine', 'Medium-fine', 'Medium', 'Medium-coarse', 'Coarse'][Math.min(4, Math.floor(state.grind / 20.01))];

function createSim() {
  const opt = { perm: permeability(), flow: state.flow, kettleTemp: state.temp, roastDays: state.roast, roast: roastLevel() };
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
  requestAnimationFrame(() => chart.draw());
}

function startAuto() {
  if (hist.length > 20) lastRun = { hist: hist.slice() };
  updateLastRunKey();
  sim.reset();
  clearRun();
  auto = new AutoBrew(sim, { flow: state.flow, ratio: state.ratio, circle: state.pattern === 'circles' ? CIRCLE : null, ...agitation() });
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
  $('pauseText').textContent = on ? 'Pause' : 'Resume';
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
  if ((e.target as Element).closest('.stage-ui')) return;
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
  const paint = (): void => {
    const min = +el.min, max = +el.max;
    el.style.setProperty('--p', (((+el.value - min) / (max - min)) * 100).toFixed(1) + '%');
  };
  const apply = () => { state[key] = +el.value; out.textContent = fmt(); paint(); updateRecipe(); if (onChange) onChange(); };
  el.addEventListener('input', apply);
  out.textContent = fmt(); paint();
}
bindRange('flow', 'flow', () => state.flow.toFixed(1) + ' g/s', () => { if (auto) auto.flow = state.flow; else sim.flow = state.flow; });
// Sideways the spout follows the pointer; its height is set here, for the recipe and for pouring by hand.
bindRange('height', 'height', () => (state.height === 0 ? 'At the bed' : state.height + ' cm'), () => {
  target.y = kettleY();
  if (auto) auto.y = target.y;
});
bindRange('temp', 'temp', () => state.temp + ' °C', () => { sim.kettleTemp = state.temp; });
bindRange('grind', 'grind', () => grindName(), () => sim.setPermeability(permeability()));
bindRange('dose', 'dose', () => state.dose + ' g', () => {
  fitBed();
  sim.buildBed();
  if (state.mode === 'auto') startAuto(); else resetIdle();
});
// Darker beans are lighter for their volume, so the same dose fills a taller bed.
bindRange('level', 'level', () => ROASTS[roastLevel()].name, () => {
  sim.setRoast(roastLevel());
  fitBed();
  sim.buildBed();
  if (state.mode === 'auto') startAuto(); else resetIdle();
});
// The grounds' CO₂ is set when they are put in dry, so a new roast age starts again.
bindRange('roast', 'roast', () => state.roast + ' days ago', () => {
  sim.roastDays = state.roast;
  if (state.mode === 'auto') startAuto(); else resetIdle();
});
// The recipe pours until it reaches the new total, so this can change mid-brew.
bindRange('ratio', 'ratio', () => '1 : ' + state.ratio, () => { if (auto) auto.ratio = state.ratio; });

function bindSegment(name: string, key: SegmentKey, onChange?: () => void): void {
  for (const el of document.querySelectorAll<HTMLInputElement>(`input[name="${name}"]`)) {
    // The radio values are exactly the values of these fields (index.html).
    el.addEventListener('change', () => { if (el.checked) { (state as Record<SegmentKey, string | number>)[key] = isNaN(+el.value) ? el.value : +el.value; if (onChange) onChange(); } });
  }
}
bindSegment('view', 'view', updateScaleLegend);
$('playrate').addEventListener('click', () => {
  const i = SPEEDS.indexOf(state.speed);
  state.speed = SPEEDS[(i + 1) % SPEEDS.length];
  $('playrate').textContent = speedLabel(state.speed);
  $('playrate').setAttribute('aria-label', 'Playback speed: ' + speedLabel(state.speed));
});
const setupBtn = $('setupBtn'), setupBody = $('setupBody');
setupBtn.addEventListener('click', () => {
  const open = setupBtn.getAttribute('aria-expanded') !== 'true';
  setupBtn.setAttribute('aria-expanded', String(open));
  setupBody.hidden = !open;
});
for (const el of document.querySelectorAll<HTMLButtonElement>('[data-control]')) {
  el.addEventListener('click', () => {
    const input = document.getElementById(el.dataset.control || '') as HTMLInputElement | null;
    if (!input) return;
    input.focus({ preventScroll: false });
    input.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  });
}
const rebuild = () => {
  const wasAuto = state.mode === 'auto';
  createSim();
  if (wasAuto) startAuto(); else resetIdle();
};
bindSegment('detail', 'detail', () => { rebuild(); updateModelText(); });
// What the grid settings and the note under the controls say depends on the model.
function updateModelText() {
  const d3 = state.model === '3d', sizes = d3 ? DETAIL_3D : DETAIL;
  // Only the 3D model can tell one side of the dripper from the other.
  for (const el of document.querySelectorAll<HTMLInputElement>('input[name="pattern"]')) el.disabled = !d3;
  $('patternField').classList.toggle('off', !d3);
  $('patternField').title = d3 ? '' : 'Only the 3D model can pour off centre';
  // ...or swirl: round the axis, the water cannot be set spinning.
  for (const el of document.querySelectorAll<HTMLInputElement>('input[name="agitate"]')) {
    if (el.value !== 'swirl' && el.value !== 'spin') continue;
    el.disabled = !d3;
    const label = el.parentElement;
    if (label) label.title = d3 ? '' : 'Only the 3D model can swirl';
  }
  if (!d3 && (state.agitate === 'swirl' || state.agitate === 'spin')) {
    state.agitate = 'none';
    const none = document.querySelector<HTMLInputElement>('input[name="agitate"][value="none"]');
    if (none) none.checked = true;
  }
  for (const el of document.querySelectorAll<HTMLInputElement>('input[name="detail"]')) {
    const label = el.nextElementSibling;
    if (label) label.textContent = sizes[el.value as Detail] * 1000 + ' mm';
  }
  $('modelNote').textContent = d3
    ? 'The whole dripper is solved in 3D, on coarser cells and slower than real time. The picture is a cut through its middle, and the coffee in the server is kept as one pool.'
    : 'The flow is assumed to be the same all the way round the dripper, so a pour held off centre lands on a circle.';
  const tag = document.getElementById('modelTag');
  if (tag) tag.textContent = d3 ? '3D' : '2D';
  $('setupTag').textContent = `${d3 ? '3D' : '2D'} · ${sizes[state.detail] * 1000} mm`;
}
bindSegment('model', 'model', () => { updateModelText(); rebuild(); });
bindSegment('pattern', 'pattern', () => { if (auto) auto.circle = state.pattern === 'circles' ? CIRCLE : null; });
// A brew under way picks up the change, if it has not got that far yet.
bindSegment('agitate', 'agitate', () => { if (auto) Object.assign(auto, agitation()); });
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
  const mk = (tag: string, attrs: Record<string, string | number>, parent: Element = svg): SVGElement => {
    const el = document.createElementNS(SVG, tag);
    for (const k in attrs) el.setAttribute(k, String(attrs[k]));
    parent.appendChild(el);
    return el;
  };
  const defs = mk('defs', {});
  const grad = mk('linearGradient', { id: 'chartArea', x1: 0, y1: 0, x2: 0, y2: 1 }, defs);
  const stop0 = mk('stop', { offset: '0' }, grad);
  stop0.style.setProperty('stop-color', 'var(--series-2)');
  stop0.style.setProperty('stop-opacity', '0.16');
  const stop1 = mk('stop', { offset: '1' }, grad);
  stop1.style.setProperty('stop-color', 'var(--series-2)');
  stop1.style.setProperty('stop-opacity', '0.01');
  const cross = mk('line', { class: 'cross', visibility: 'hidden' });

  const M = { l: 38, r: 16, t: 26, b: 22 };
  const H = 196;
  let W = 320, xmax = 150, ymax = 300, hover = -1;

  const X = (t: number): number => M.l + (t / xmax) * (W - M.l - M.r);
  const Y = (g: number): number => H - M.b - (g / ymax) * (H - M.t - M.b);
  const niceStep = (max: number, n: number): number => {
    const raw = max / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
    for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= raw) return m * p;
    return 10 * p;
  };
  const timeText = (t: number): string => `${Math.floor(t / 60)}:${String(Math.round(t % 60)).padStart(2, '0')}`;

  function clear(): void {
    for (const child of Array.from(svg.children)) if (child !== defs && child !== cross) child.remove();
  }

  function draw(): void {
    W = Math.max(240, wrap.clientWidth);
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const last = hist[hist.length - 1];
    const plan = brewPlan();
    const autoRun = state.mode === 'auto';
    let xTop = autoRun ? Math.max(plan.end + 10, (last ? last.t : 0) + 5) : (last ? last.t : 0) + 20;
    if (lastRun && lastRun.hist.length) xTop = Math.max(xTop, lastRun.hist[lastRun.hist.length - 1].t);
    xmax = Math.max(60, Math.ceil(xTop / 30) * 30);
    let top = Math.max(60, autoRun ? plan.total : 0);
    for (const h of hist) top = Math.max(top, h.poured);
    if (lastRun) for (const h of lastRun.hist) top = Math.max(top, h.poured);
    const step = niceStep(top * 1.05, 3);
    ymax = Math.ceil(top * 1.05 / step) * step;

    clear();

    if (autoRun) {
      const bands: [number, number, string][] = [[0, plan.t1, 'Bloom'], [plan.t1, plan.t2, 'Pour 1'], [plan.t2, plan.t3, 'Pour 2'], [plan.t3, xmax, 'Draw']];
      bands.forEach(([a, b, name], i) => {
        if (i % 2 === 0) mk('rect', { x: X(a), y: Y(ymax), width: Math.max(0, X(b) - X(a)), height: Y(0) - Y(ymax), class: 'band' });
        mk('path', { d: `M${X(a).toFixed(1)} ${Y(ymax)}V${Y(0)}`, class: 'divider' });
        const label = mk('text', { x: (X(a) + X(b)) / 2, y: Y(ymax) - 9, class: 'lbl', 'text-anchor': 'middle' });
        label.textContent = name;
      });
    }

    for (let g = 0; g <= ymax + 1e-9; g += step) {
      mk('path', { d: `M${M.l} ${Y(g)}H${W - M.r}`, class: g === 0 ? 'axis' : 'grid' });
      const label = mk('text', { x: M.l - 8, y: Y(g) + 3.2, class: 'tick', 'text-anchor': 'end' });
      label.textContent = String(g) + (g === ymax ? ' g' : '');
    }
    for (let t = 0; t <= xmax + 1e-9; t += 30) {
      const label = mk('text', { x: X(t), y: H - 5, class: 'tick', 'text-anchor': t === 0 ? 'start' : t >= xmax ? 'end' : 'middle' });
      label.textContent = timeText(t);
    }

    if (autoRun) {
      mk('path', { d: `M${M.l} ${Y(plan.total)}H${W - M.r}`, class: 'target' });
      const label = mk('text', { x: M.l + 5, y: Y(plan.total) - 6, class: 'note', 'text-anchor': 'start' });
      label.textContent = `target ${Math.round(plan.total)} g`;
    }

    if (lastRun && lastRun.hist.length > 1) {
      let d = '';
      for (const h of lastRun.hist) d += `${d ? 'L' : 'M'}${X(h.t).toFixed(1)} ${Y(h.poured).toFixed(1)}`;
      mk('path', { d, class: 'ghost' });
    }

    if (last && hist.length > 1) {
      let d = `M${X(hist[0].t).toFixed(1)} ${Y(0)}`;
      for (const h of hist) d += `L${X(h.t).toFixed(1)} ${Y(h.inServer).toFixed(1)}`;
      d += `L${X(last.t).toFixed(1)} ${Y(0)} Z`;
      mk('path', { d, fill: 'url(#chartArea)' });
    }

    for (const s of [...SERIES].reverse()) {
      let d = '';
      for (const h of hist) d += `${d ? 'L' : 'M'}${X(h.t).toFixed(1)} ${Y(h[s.key]).toFixed(1)}`;
      if (d) mk('path', { d, class: 'line', style: `stroke: var(${s.css})` });
    }

    if (last) {
      mk('path', { d: `M${X(last.t).toFixed(1)} ${Y(ymax)}V${Y(0)}`, class: 'cursor' });
      for (const s of SERIES) mk('circle', { cx: X(last.t), cy: Y(last[s.key]), r: 4, class: 'dot', style: `fill: var(${s.css})` });
    }

    svg.appendChild(cross);
    if (hover >= 0 && hist.length) showTip(Math.min(hover, hist.length - 1));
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
const legend = $('legend');
const legendVals = SERIES.map((s) => {
  const li = document.createElement('li');
  const key = document.createElement('i'); key.style.background = `var(${s.css})`;
  const name = document.createElement('span'); name.textContent = s.name;
  const val = document.createElement('b'); val.textContent = '0.0 g';
  li.append(key, name, val);
  legend.appendChild(li);
  return val;
});
const lastKey = document.createElement('li');
lastKey.className = 'lastrun'; lastKey.hidden = true;
lastKey.append(document.createElement('i'), Object.assign(document.createElement('span'), { textContent: 'Last run' }));
legend.appendChild(lastKey);
function updateLastRunKey(): void { lastKey.hidden = !lastRun; }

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

// ---- Recipe strip, plan and phase bar -------------------------------------
function updateRecipe(): void {
  $('recipeDose').innerHTML = state.dose.toFixed(1) + '<em>g</em>';
  $('recipeRatio').textContent = '1:' + state.ratio;
  $('recipeWater').innerHTML = Math.round(state.ratio * state.dose) + '<em>g</em>';
  $('recipeTemp').innerHTML = state.temp + '<em>°C</em>';
  renderPlan();
}

function renderPlan(): void {
  const p = brewPlan();
  const steps: [number, number, string][] = [[p.bloom, p.t1, 'Bloom'], [p.p1, p.t2 - p.t1, 'Pour 1'], [p.p2, p.t3 - p.t2, 'Pour 2']];
  const box = $('planSteps');
  box.textContent = '';
  steps.forEach(([g, t, name], i) => {
    const div = document.createElement('div');
    div.dataset.step = String(i);
    const b = document.createElement('b'); b.textContent = Math.round(g) + ' g';
    const span = document.createElement('span'); span.textContent = `${name} · ${fmtClock(t)}`;
    div.append(b, span);
    box.append(div);
  });
  highlightPlan();
}

function highlightPlan(): void {
  const active = !auto || auto.done ? -1 : auto.phase <= 1 ? 0 : auto.phase <= 3 ? 1 : 2;
  for (const el of document.querySelectorAll<HTMLElement>('#planSteps > div')) {
    el.classList.toggle('on', Number(el.dataset.step) === active);
  }
}

function renderPhaseBar(now: number): void {
  const bar = $('phaseBar');
  bar.textContent = '';
  if (!auto) return;
  const p = brewPlan();
  const spans = [p.t1, p.t2 - p.t1, p.t3 - p.t2, Math.max(12, p.end - p.t3)];
  const total = spans.reduce((a, b) => a + b, 0);
  let start = 0;
  for (const d of spans) {
    const i = document.createElement('i');
    i.style.flex = String(d / total);
    if (now >= start + d) i.className = 'done';
    else if (now >= start) i.className = 'now';
    bar.append(i);
    start += d;
  }
}

function setPlanNote(phase: string, t: number): void {
  const el = $('planNote');
  el.textContent = '';
  const dot = document.createElement('i');
  el.append(dot, document.createTextNode(`${fmtClock(t)} · ${phase}`));
}

// ---- Readouts --------------------------------------------------------------
// Free water in the dripper: what is not sitting in the pores of the bed.
const standing = (s: Stats): number => Math.max(0, s.inDripper - s.inBed);
function updateReadouts(perf: { steps: number; ratio: number }): void {
  const s = lastStats;
  if (!s) return;
  $('clock').textContent = fmtClock(s.time);
  let phase = 'By hand';
  if (!state.running) phase = 'Paused';
  else if (sim.stirLeft > 0) phase = 'Stir';
  else if ('swirlLeft' in sim && sim.swirlLeft > 0) phase = 'Swirl';
  else if (state.mode === 'auto' && auto) phase = auto.label;
  else if (sim.pouring) phase = 'Pouring';
  else if (s.poured === 0) phase = 'Ready';
  else if (standing(s) > 0.3) phase = 'Draw down';
  $('phase').textContent = phase;
  renderPhaseBar(s.time);
  setPlanNote(phase, s.time);
  highlightPlan();

  legendVals[0].textContent = s.poured.toFixed(1) + ' g';
  legendVals[1].textContent = s.inServer.toFixed(1) + ' g';
  legendVals[2].textContent = standing(s).toFixed(1) + ' g';

  $('sRatio').textContent = s.poured > 0.5 ? '1 : ' + (s.poured / s.dose).toFixed(1) : '–';
  $('sHeld').textContent = s.held.toFixed(1);
  // Share of the grounds' CO₂ that the water has driven out.
  $('sGas').textContent = s.co2.start > 0 && s.co2.left < s.co2.start ? Math.round(100 * (1 - s.co2.left / s.co2.start)).toString() : '–';
  // Grounds still dry, once the water has started to soak in.
  $('sDry').textContent = s.absorbed > 0 ? (100 * s.dry).toFixed(s.dry < 0.1 ? 1 : 0) : '–';
  // How much harder the bottom of the bed has become to flow through.
  $('sClog').textContent = s.poured > 0.5 ? '+' + Math.round((s.clog - 1) * 100) : '–';
  const cup = s.inServer > 1;
  $('sTds').textContent = cup ? (s.tds * 100).toFixed(2) : '–';
  $('sEy').textContent = cup ? (s.ey * 100).toFixed(1) : '–';
  const deg = (t: number): string => Number.isFinite(t) ? t.toFixed(0) : '–';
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
  $('sDrip').textContent = Math.max(0, rate).toFixed(1);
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
    chart.draw();
    updateTable();
  }
}

createSim();
updateScaleLegend();
updateModelText();
updateRecipe();
startAuto();
updateLastRunKey();
if (/[?&]idle\b/.test(location.search)) resetIdle();
// Where the browser compiles the WebAssembly loops only in the background, the first 3D
// run starts in JavaScript and is restarted on them as soon as they are ready.
kernelsReady.then((ok: boolean) => { if (ok && is3D(sim) && !sim.K && sim.time < 1) rebuild(); });
requestAnimationFrame(frame);
