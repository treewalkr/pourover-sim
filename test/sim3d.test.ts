// Physics checks for the 3D solver. Run with: npm test
import test from 'node:test';
import assert from 'node:assert/strict';
import { Sim, AutoBrew, v60Scene } from '../src/sim.ts';
import { Sim3D } from '../src/sim3d.ts';

const mm = 1e-3;

function run(sim: Sim3D, seconds: number, each?: () => void): void {
  const end = sim.time + seconds;
  while (sim.time < end) { sim.step(sim.suggestDt()); if (each) each(); }
}
const mass = (sim: Sim3D): number => { let m = 0; for (let p = 0; p < sim.n; p++) m += sim.pm[p]; return m; };
/** Height of the grounds (m) in the column of cells at (x, z) from the axis. */
const bedHeight = (sim: Sim3D, x: number, z: number): number => {
  const i = Math.floor((x + sim.xoff) / sim.h), k = Math.floor((z + sim.zoff) / sim.h);
  let t = 0;
  for (let j = sim.jLow; j <= sim.jBedTop; j++) t += Math.min(1, sim.theta[i + j * sim.sy + k * sim.sz]);
  return t * sim.h;
};

test('3D: the grid holds the right dose and the paper has the right opening', () => {
  for (const dose of [10, 15, 20]) {
    const sim = new Sim3D(v60Scene({ dose }), { h: 4 * mm });
    assert.ok(Math.abs(sim.stats().dose - dose) < 1e-6, `dose ${sim.stats().dose} g`);
  }
  const sim = new Sim3D(v60Scene(), { h: 3 * mm });
  // Open area of the cell faces at the bottom of the paper against the 4.4 mm hole.
  let area = 0;
  for (let k = 0; k < sim.nz; k++) for (let i = 0; i < sim.nx; i++) {
    const x = (i + 0.5) * sim.h - sim.xoff, z = (k + 0.5) * sim.h - sim.zoff;
    if (Math.hypot(x, z) < 6 * mm) area += sim.wv[i + sim.jLow * sim.sy + k * sim.sz] * sim.h * sim.h;
  }
  const hole = Math.PI * (2.2 * mm) ** 2;
  assert.ok(Math.abs(area / hole - 1) < 0.15, `opening ${(area * 1e6).toFixed(1)} mm², should be ${(hole * 1e6).toFixed(1)}`);
});

test('3D: the WebAssembly loops give the same numbers as the JavaScript, bit for bit', () => {
  const make = (kernels: boolean) => {
    const scene = v60Scene({ dose: 15 });
    const sim = new Sim3D(scene, { h: 4 * mm, kernels });
    sim.setKettle(sim.x0 + 15 * mm, scene.bedTop() + 100 * mm);
    sim.pouring = true;
    return sim;
  };
  const js = make(false), wa = make(true);
  assert.ok(!js.K && wa.K, 'the kernels load under Node');
  while (js.time < 3) {
    const dt = js.suggestDt();
    assert.equal(wa.suggestDt(), dt);
    js.step(dt); wa.step(dt);
  }
  assert.equal(wa.n, js.n, 'same number of particles');
  for (const k of ['px', 'py', 'pz', 'pvx', 'pvy', 'pvz', 'C', 'pm', 'pT', 'pc', 'pf', 'pg'] as const) {
    const len = (k === 'C' ? 9 : 1) * js.n;
    for (let i = 0; i < len; i++) if (!Object.is(js[k][i], wa[k][i])) assert.fail(`${k}[${i}]: ${js[k][i]} in JavaScript, ${wa[k][i]} in WebAssembly`);
  }
  for (const k of ['u', 'v', 'w', 'p', 'theta', 'soaked', 'sol'] as const) {
    for (let i = 0; i < js.N; i++) if (!Object.is(js[k][i], wa[k][i])) assert.fail(`${k}[${i}] differs`);
  }
  assert.deepEqual(wa.stats(), js.stats());
});

test('3D: a pool in the cone stays still and does not leak through the wall', () => {
  const scene = v60Scene();
  // A bed this tight is effectively a plug, so the pool above it should just sit there.
  const sim = new Sim3D(scene, { h: 4 * mm, perm: 1e-16, absorbRatio: 0 });
  const R = 70 * mm;
  sim.fillBox(scene.cx - R, scene.cone.yOut + 0.5 * mm, -R, scene.cx + R, 165 * mm, R,
    (x, y, z) => Math.hypot(x - scene.cx, z) < scene.coneRadius(y));
  const m0 = mass(sim);
  assert.ok(m0 > 0.12 && m0 < 0.15, `seeded ${(m0 * 1e3).toFixed(1)} g`);
  run(sim, 2);
  const s = sim.stats();
  assert.ok(Math.abs(s.inDripper + s.inServer + s.spilled - m0 * 1e3) < 1e-6, 'water is conserved');
  assert.ok(s.inServer < 0.3 && s.spilled < 0.01, `leaked ${s.inServer.toFixed(3)} g to the server, ${s.spilled.toFixed(3)} g outside`);
  let s2 = 0, top = 0;
  for (let p = 0; p < sim.n; p++) {
    s2 += sim.pvx[p] ** 2 + sim.pvy[p] ** 2 + sim.pvz[p] ** 2;
    const x = sim.sceneX(p), y = sim.sceneY(p), z = sim.sceneZ(p);
    if (y > top) top = y;
    assert.ok(Math.hypot(x - scene.cx, z) < scene.coneRadius(y) + 1 * mm || y < scene.cone.yOut, 'water stays inside the paper');
  }
  assert.ok(Math.sqrt(s2 / sim.n) < 0.003, `rms speed ${Math.sqrt(s2 / sim.n)} m/s`);
  assert.ok(Math.abs(top - 165 * mm) < 4 * mm, `surface at ${(top * 1e3).toFixed(1)} mm`);
});

test('3D: a pour held to one side lands, digs and soaks in on that side', () => {
  const scene = v60Scene({ dose: 15 });
  const sim = new Sim3D(scene, { h: 4 * mm, clumps: 0 }); // every ground soaks up its fill: no dry pockets
  const off = 20 * mm;
  sim.setKettle(sim.x0 + off, scene.bedTop() + 100 * mm);
  assert.ok(Math.abs(sim.kx - sim.x0 - off) < 1e-9 && sim.kz === 0, 'the spout is where it was put');
  const before = [bedHeight(sim, off, 0), bedHeight(sim, -off, 0)];
  sim.pouring = true;
  run(sim, 1.5);
  // Early on, the water is where it was poured: the far side of the bed is still dry.
  let near = 0, far = 0;
  for (let p = 0; p < sim.n; p++) { if (sim.px[p] > sim.xoff) near += sim.pm[p]; else far += sim.pm[p]; }
  assert.ok(near > 4 * far, `${(near * 1e3).toFixed(1)} g on the side of the pour, ${(far * 1e3).toFixed(1)} g on the other`);
  let wetNear = 0, wetFar = 0;
  for (let n = 0; n < sim.nBed; n++) {
    const c = sim.bedList[n], i = c % sim.sy;
    if ((i + 0.5) * sim.h > sim.xoff + 6 * mm) wetNear += sim.soaked[c]; else if ((i + 0.5) * sim.h < sim.xoff - 6 * mm) wetFar += sim.soaked[c];
  }
  assert.ok(wetNear > 3 * wetFar, `grounds soaked ${(wetNear * 1e3).toFixed(1)} g on the side of the pour, ${(wetFar * 1e3).toFixed(1)} g on the other`);
  run(sim, 6.5);
  sim.pouring = false;
  run(sim, 6);
  // The stream dug where it landed and not across the axis from there.
  const dugNear = before[0] - bedHeight(sim, off, 0), dugFar = before[1] - bedHeight(sim, -off, 0);
  assert.ok(dugNear > 2.5 * mm, `dug ${(dugNear * 1e3).toFixed(1)} mm under the stream`);
  assert.ok(dugFar < 0.4 * dugNear, `dug ${(dugFar * 1e3).toFixed(1)} mm on the far side, ${(dugNear * 1e3).toFixed(1)} mm under the stream`);
  // By now the whole bed is wet, and everything is accounted for.
  const s = sim.stats();
  assert.ok(Math.abs(s.absorbed - 15) < 0.2, `grounds soaked up ${s.absorbed.toFixed(1)} g`);
  assert.ok(Math.abs(s.inDripper + s.inServer + s.absorbed + s.spilled - s.poured) < 1e-6, 'water is conserved');
  assert.ok(Math.abs(s.grounds.bed + s.grounds.afloat + s.grounds.lost - 15) < 1e-6, 'grounds are conserved');
  assert.ok(s.grounds.lost < 1e-3 && s.spilled < 0.1, `lost ${s.grounds.lost} g of grounds, spilled ${s.spilled} g`);
});

test('3D: a full recipe conserves mass and heat and brews something plausible', () => {
  const sim = new Sim3D(v60Scene({ dose: 15 }), { h: 4 * mm });
  const auto = new AutoBrew(sim, { ratio: 15 });
  let last = 0, next = 0, firstDrip: number | null = null;
  while (sim.time < 320 && !auto.done) {
    const dt = sim.suggestDt();
    auto.update(dt);
    sim.step(dt);
    assert.ok(Number.isFinite(sim.vmax), 'velocities stay finite');
    if (sim.time >= next) {
      next += 0.5;
      const s = sim.stats();
      auto.observe(s, sim.time - last); last = sim.time;
      if (firstDrip === null && s.inServer > 0.5) firstDrip = sim.time;
    }
  }
  const s = sim.stats();
  assert.ok(auto.done, 'the brew finishes');
  const sum = s.inDripper + s.inServer + s.absorbed + s.spilled;
  assert.ok(Math.abs(sum - s.poured) < 1e-6, `poured ${s.poured} vs accounted ${sum}`);
  assert.ok(Math.abs(s.poured - 225) < 0.5, `poured ${s.poured.toFixed(1)} g`);
  assert.ok(s.spilled < 0.3, `spilled ${s.spilled} g`);
  assert.ok(firstDrip !== null && firstDrip > 3, `first drip at ${firstDrip} s`);
  assert.ok(Math.abs(s.held / s.dose - 1.8) < 0.3, `held ${(s.held / s.dose).toFixed(2)} g/g`);
  assert.ok(s.inDripper - s.inBed < 0.5, `${(s.inDripper - s.inBed).toFixed(2)} g left standing on the bed`);
  assert.ok(s.clog > 1.2 && s.clog < 3, `resistance at the paper ×${s.clog.toFixed(2)}`);
  const f = s.fines;
  assert.ok(Math.abs((f.loose + f.moving + f.atPaper + f.lost) / f.start - 1) < 1e-4, 'fines are conserved');
  assert.ok(Math.abs(s.grounds.bed + s.grounds.afloat + s.grounds.lost - 15) < 1e-6 && s.grounds.lost < 1e-3, 'grounds are conserved');
  const hb = (s.heat.water + s.heat.bed + s.heat.equipment + s.heat.air + s.heat.lost - s.heat.start - s.heat.poured) / s.heat.poured;
  assert.ok(Math.abs(hb) < 1e-6, `heat balance off by ${hb.toExponential(1)}`);
  assert.ok(sim.time > 100 && sim.time < 230, `brew time ${sim.time.toFixed(0)} s`);
  assert.ok(s.tds > 0.008 && s.tds < 0.022, `TDS ${(s.tds * 100).toFixed(2)} %`);
  assert.ok(s.ey > 0.12 && s.ey < 0.27, `extraction ${(s.ey * 100).toFixed(1)} %`);
  assert.ok(s.cupTemp > 60 && s.cupTemp < 85, `cup at ${s.cupTemp.toFixed(1)} °C`);
});

test('3D: a recipe poured in circles takes the stream round the axis and wets every side', () => {
  const sim = new Sim3D(v60Scene({ dose: 15 }), { h: 4 * mm });
  const auto = new AutoBrew(sim, { ratio: 15, circle: { radius: 14 * mm, period: 2 } });
  const seen = [0, 0, 0, 0];
  let rMax = 0, rMin = 1;
  while (sim.time < 6) {
    const dt = sim.suggestDt();
    auto.update(dt);
    sim.step(dt);
    if (!sim.pouring) continue;
    seen[(sim.kx > sim.x0 ? 0 : 1) + (sim.kz > 0 ? 0 : 2)]++;
    rMax = Math.max(rMax, sim.kr); rMin = Math.min(rMin, sim.kr);
  }
  assert.ok(seen.every((n) => n > 50), `steps with the spout in each quarter: ${seen}`);
  assert.ok(rMax < 14.01 * mm && rMax > 12 * mm && rMin > 4 * mm && rMin < 8 * mm, `radius from ${(rMin * 1e3).toFixed(1)} to ${(rMax * 1e3).toFixed(1)} mm`);
  // Water has been soaked up in all four quarters of the bed, none far behind the others.
  const q = [0, 0, 0, 0];
  for (let n = 0; n < sim.nBed; n++) {
    const c = sim.bedList[n], i = c % sim.sy, k = Math.floor(c / sim.sz);
    q[((i + 0.5) * sim.h > sim.xoff ? 0 : 1) + ((k + 0.5) * sim.h > sim.zoff ? 0 : 2)] += sim.soaked[c];
  }
  assert.ok(Math.min(...q) > 0.4 * Math.max(...q), `soaked by quarter: ${q.map((v) => (v * 1e3).toFixed(1))} g`);
  const s = sim.stats();
  assert.ok(Math.abs(s.inDripper + s.inServer + s.absorbed + s.spilled - s.poured) < 1e-6, 'water is conserved');
  // The solver that is the same all the way round has no use for the pattern and pours down the middle.
  const flat = new Sim(v60Scene({ dose: 15 }), { h: 2 * mm });
  const a2 = new AutoBrew(flat, { circle: { radius: 14 * mm, period: 2 } });
  for (let n = 0; n < 50; n++) { const dt = flat.suggestDt(); a2.update(dt); flat.step(dt); }
  assert.ok(Math.abs(flat.kx - flat.x0) < 1e-9, 'the other model still pours on the axis');
});

test('3D: a spoon stirring the bloom spins the water round the axis, which the bed soon stops; no grounds or water go missing', () => {
  const sim = new Sim3D(v60Scene(), { h: 4 * mm, roastDays: 3 });
  const auto = new AutoBrew(sim, { stir: 3 });
  // Angular momentum about the axis per kilogram of water, m²/s.
  const spin = (): number => {
    let l = 0, m = 0;
    for (let p = 0; p < sim.n; p++) {
      const x = sim.px[p] - sim.xoff, z = sim.pz[p] - sim.zoff;
      l += sim.pm[p] * (x * sim.pvz[p] - z * sim.pvx[p]); m += sim.pm[p];
    }
    return l / m;
  };
  let during = 0, start = -1;
  run(sim, 18, () => {
    auto.update(sim.lastDt);
    if (sim.stirLeft > 0) { if (start < 0) start = sim.time; during = Math.max(during, spin()); }
  });
  assert.ok(start > 0, 'the stir starts once the bloom is poured');
  assert.ok(during > 1e-4, `${(during * 1e6).toFixed(0)} mm²/s of spin while stirring`);
  assert.ok(Math.abs(spin()) < 0.1 * during, `${(spin() * 1e6).toFixed(0)} mm²/s left at 18 s`);
  const s = sim.stats();
  const grounds = s.grounds.bed + s.grounds.afloat + s.grounds.lost;
  assert.ok(Math.abs(grounds - 15) < 1e-3, `${grounds.toFixed(4)} g of grounds`);
  const lost = s.poured - s.inDripper - s.inServer - s.absorbed - s.spilled;
  assert.ok(Math.abs(lost) < 1e-3, `${lost.toFixed(4)} g of water unaccounted for`);
});
