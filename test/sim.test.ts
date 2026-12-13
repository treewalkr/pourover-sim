// Physics checks for the solver. Run with: npm test
import test from 'node:test';
import assert from 'node:assert/strict';
import { Sim, AutoBrew, v60Scene, FLUID, ROASTS, type RoastLevel } from '../src/sim.ts';

const mm = 1e-3;

function run(sim: Sim, seconds: number, each?: () => void): void {
  const end = sim.time + seconds;
  while (sim.time < end) { sim.step(sim.suggestDt()); if (each) each(); }
}
const rms = (sim: Sim): number => {
  let s = 0;
  for (let p = 0; p < sim.n; p++) s += sim.pvx[p] ** 2 + sim.pvy[p] ** 2;
  return Math.sqrt(s / Math.max(1, sim.n));
};
const percentile = (arr: number[], q: number): number => arr.slice().sort((a, b) => a - b)[Math.floor(arr.length * q)];
const mass = (sim: Sim): number => { let m = 0; for (let p = 0; p < sim.n; p++) m += sim.pm[p]; return m; };
const region = (sim: Sim, p: number) => sim.scene.region!(sim.sceneX(p), sim.py[p]);

test('still water stays still and keeps its level in the server', () => {
  const sim = new Sim(v60Scene(), { h: 2 * mm });
  // A 40 mm deep disc of water filling the 42 mm radius server.
  sim.fillRect(0, 11 * mm, 42 * mm, 51 * mm);
  const m0 = mass(sim);
  const disc = 1000 * Math.PI * (42 * mm) ** 2 * 40 * mm;
  assert.ok(Math.abs(m0 / disc - 1) < 0.01, `seeded ${(m0 * 1000).toFixed(1)} g for a ${(disc * 1000).toFixed(1)} g disc`);
  run(sim, 2);
  assert.ok(Math.abs(mass(sim) / m0 - 1) < 1e-12, 'no water lost');
  assert.ok(rms(sim) < 0.002, `rms speed ${rms(sim)} m/s`);
  const top = percentile(Array.from(sim.py.subarray(0, sim.n)), 0.99);
  assert.ok(Math.abs(top - 51 * mm) < 1.5 * mm, `surface at ${top * 1000} mm`);
  for (let p = 0; p < sim.n; p++) assert.equal(region(sim, p), 1, 'water stays in the server');
});

test('sloped cone walls hold a hydrostatic pool without leaking or stirring', () => {
  const scene = v60Scene();
  // A bed this tight is effectively a plug, so the pool above it should just sit there.
  const sim = new Sim(scene, { h: 2 * mm, perm: 1e-16, absorbRatio: 0 });
  for (let y = scene.cone.yOut + 0.5 * mm; y < 165 * mm; y += 1 * mm) sim.fillRect(0, y, scene.coneRadius(y), y + 1 * mm);
  const m0 = mass(sim);
  run(sim, 2);
  assert.ok(Math.abs(mass(sim) / m0 - 1) < 1e-12, 'no water lost');
  assert.ok(rms(sim) < 0.002, `rms speed ${rms(sim)} m/s`);
  let outside = 0;
  for (let p = 0; p < sim.n; p++) if (region(sim, p) !== 0) outside++;
  assert.equal(outside, 0, 'nothing escapes the cone');
});

test("flow through a porous plug follows Darcy's law", () => {
  // A round column of 15 mm radius: 30 mm of porous medium under a falling head of water.
  const R = 15 * mm;
  const scene = {
    width: 24 * mm, height: 150 * mm,
    sdf(x: number) { return Math.abs(x - 16.5 * mm) - 1.5 * mm; },
    inBed(x: number, y: number) { return y >= 40 * mm && y <= 70 * mm; },
  };
  const K = 1.2e-10, L = 30 * mm, top = 70 * mm;
  // A plain porous plug: nothing soaks in, swells, clogs or gives off gas.
  const sim = new Sim(scene, { h: 2 * mm, perm: K, absorbRatio: 0, swell: 0, finesShare: 0, co2Fresh: 0 });
  sim.fillRect(0, 40 * mm, R, 120 * mm);
  const alpha = sim.nu / K;
  const passed = () => { let b = sim.lostMass; for (let p = 0; p < sim.n; p++) if (sim.py[p] < 40 * mm) b += sim.pm[p]; return b; };
  const ratios: number[] = [], holdup: number[] = [];
  let lastT = 0, lastOut = 0;
  run(sim, 6, () => {
    if (sim.time - lastT < 0.5) return;
    let ymax = 0, inPlug = 0;
    for (let p = 0; p < sim.n; p++) {
      if (sim.py[p] > ymax) ymax = sim.py[p];
      if (sim.py[p] >= 40 * mm && sim.py[p] < top) inPlug += sim.pm[p];
    }
    const out = passed();
    const measured = (out - lastOut) / (sim.rho * Math.PI * R * R) / (sim.time - lastT);
    const head = ymax - top;
    if (sim.time > 1 && head > 8 * mm) {
      ratios.push(measured / (sim.g * (head + L) / (alpha * L)));
      holdup.push(inPlug / (sim.rho * Math.PI * R * R * L));
    }
    lastT = sim.time; lastOut = out;
  });
  assert.ok(ratios.length >= 4, 'enough samples');
  const mean = ratios.reduce((a, b) => a + b, 0) / ratios.length;
  assert.ok(Math.abs(mean - 1) < 0.15, `measured / Darcy = ${mean.toFixed(3)}`);
  // The plug holds water in its pores only, so that water moves 1/φ times as fast as the flux.
  const held = holdup.reduce((a, b) => a + b, 0) / holdup.length;
  assert.ok(Math.abs(held / sim.porosity - 1) < 0.08, `plug is ${(held * 100).toFixed(1)} % water for a porosity of ${sim.porosity * 100} %`);
});

test('dry grounds draw water in at the Lucas–Washburn rate', () => {
  // No gravity: a slab of water under a column of dry, gas-free grounds is pulled in by capillary suction alone.
  const R = 15 * mm, y0 = 60 * mm;
  const scene = { width: 24 * mm, height: 150 * mm, sdf(x: number) { return Math.abs(x - 16.5 * mm) - 1.5 * mm; }, inBed(x: number, y: number) { return y >= y0; } };
  const K = 1.2e-10, suction = 200, soak = 0.05;
  const sim = new Sim(scene, { h: 2 * mm, perm: K, gravity: 0, sigma: 0, ambient: 93, swell: 0, finesShare: 0, co2Fresh: 0, absorbRatio: soak, capDry: suction });
  sim.fillRect(0, 30 * mm, R, y0);
  const m0 = mass(sim);
  // Room for water in a unit of bed: the pores, plus what the grounds soak up.
  const room = sim.porosity + soak * sim.bulkDensity / sim.rho;
  const ratios: number[] = [];
  let next = 1.5; // once the slab is moving
  run(sim, 3.01, () => {
    if (sim.time < next) return;
    next += 0.5;
    let inBed = 0;
    for (let p = 0; p < sim.n; p++) if (sim.py[p] > y0) inBed += sim.pm[p];
    const front = (inBed + sim.absorbedMass) / (sim.rho * Math.PI * R * R * room);
    ratios.push(front / Math.sqrt(2 * K * suction * sim.time / (sim.nu * sim.rho * room)));
  });
  assert.ok(Math.abs(mass(sim) + sim.absorbedMass - m0) < 1e-12, 'no water lost');
  for (const r of ratios) assert.ok(Math.abs(r - 1) < 0.15, `front / Washburn = ${ratios.map((x) => x.toFixed(2)).join(', ')}`);
});

test('a drained bed stays wet: capillary suction holds the water in its pores', () => {
  const drain = (capEntry: number) => {
    const sim = new Sim(v60Scene({ dose: 15 }), { h: 2.25 * mm, capEntry });
    sim.pouring = true;
    run(sim, 10);
    sim.pouring = false;
    run(sim, 50);
    const before = sim.stats().inServer;
    run(sim, 5);
    const s = sim.stats();
    let room = 0;
    for (let k = 0; k < sim.nBed; k++) { const c = sim.bedList[k]; room += sim.bedMass[c] / sim.bulkDensity * sim.rho * sim.por[c]; }
    return { s, filled: s.inBed / (room * 1000), dripping: s.inServer - before };
  };
  const held = drain(1200), free = drain(0);
  assert.ok(held.filled > 0.8, `pores are ${(held.filled * 100).toFixed(0)} % full after draining`);
  assert.ok(held.dripping < 0.05, `still dripping ${held.dripping.toFixed(3)} g in 5 s`);
  assert.ok(Math.abs(held.s.held / held.s.dose - 2) < 0.25, `grounds keep ${(held.s.held / held.s.dose).toFixed(2)} g/g`);
  assert.ok(held.s.inDripper - held.s.inBed < 0.3, 'no water is left standing on the bed');
  // Without the suction the pores empty into the server.
  assert.ok(free.filled < 0.4, `without suction the pores are ${(free.filled * 100).toFixed(0)} % full`);
});

test('fines wash down to the paper and slow the flow', () => {
  const R = 15 * mm;
  const scene = {
    width: 24 * mm, height: 150 * mm,
    sdf(x: number) { return Math.abs(x - 16.5 * mm) - 1.5 * mm; },
    inBed(x: number, y: number) { return y >= 40 * mm && y <= 70 * mm; },
  };
  const drained = (finesShare: number) => {
    // The test is short, so the fines are made quick to move and strong to clog.
    const sim = new Sim(scene, { h: 2 * mm, perm: 3e-10, absorbRatio: 0, swell: 0, finesShare, finesPickup: 4, clogGain: 150 });
    sim.fillRect(0, 40 * mm, R, 130 * mm);
    run(sim, 3);
    let out = sim.lostMass;
    for (let p = 0; p < sim.n; p++) if (sim.py[p] < 40 * mm) out += sim.pm[p];
    return { out, s: sim.stats() };
  };
  const clean = drained(0), dusty = drained(0.03);
  const f = dusty.s.fines;
  assert.ok(f.start > 0 && Math.abs((f.loose + f.moving + f.atPaper + f.lost) / f.start - 1) < 1e-4, 'every grain of fines is accounted for');
  assert.ok(f.atPaper > 0.3 * f.start, `${(f.atPaper / f.start * 100).toFixed(0)} % of the fines reached the paper`);
  assert.ok(dusty.s.clog > 1.5 && clean.s.clog === 1, `resistance at the paper ×${dusty.s.clog.toFixed(2)}`);
  assert.ok(dusty.out < 0.9 * clean.out, `${(dusty.out * 1000).toFixed(1)} g through with fines, ${(clean.out * 1000).toFixed(1)} g without`);
});

test('the pour digs into the bed; the grounds it lifts settle back and none go missing', () => {
  const sim = new Sim(v60Scene({ dose: 15 }), { h: 2.25 * mm });
  const cells = sim.nx * sim.ny;
  // Height of the grounds on the axis, and the grams of grounds the water is carrying.
  const axis = () => { let t = 0; for (let j = sim.jLow; j <= sim.jBedTop; j++) t += Math.min(1, sim.theta[sim.pad + j * sim.nx]); return t * sim.h; };
  const afloat = () => { let g = 0; for (let p = 0; p < sim.n; p++) g += sim.pg[p]; return g * 1e3; };
  const h0 = axis();
  sim.pouring = true; run(sim, 5);
  sim.pouring = false; run(sim, 15);
  sim.pouring = true;
  let deepest = 0, most = 0;
  run(sim, 10, () => { deepest = Math.max(deepest, h0 - axis()); most = Math.max(most, afloat()); });
  assert.ok(deepest > 3 * mm && deepest < 25 * mm, `crater ${(deepest * 1e3).toFixed(1)} mm deep under the stream`);
  assert.ok(most > 0.03, `${most.toFixed(3)} g of grounds in the water while pouring`);
  sim.pouring = false; run(sim, 15);
  const s = sim.stats(), g = s.grounds;
  assert.ok(g.afloat < 0.01, `${g.afloat.toFixed(4)} g still afloat 15 s after the pour`);
  assert.ok(h0 - axis() < deepest - 1 * mm, `the crater has partly filled in: ${((h0 - axis()) * 1e3).toFixed(1)} mm from ${(deepest * 1e3).toFixed(1)} mm`);
  assert.ok(Math.abs(g.bed + g.afloat + g.lost - 15) < 1e-9, `grounds ${g.bed + g.afloat + g.lost} g`);
  assert.equal(g.lost, 0);
  for (let c = 0; c < cells; c++) {
    if (!(sim.gMax[c] > 0)) { assert.equal(sim.bedMass[c], 0); continue; }
    assert.ok(sim.bedMass[c] <= sim.gMax[c] * 1.01, 'no cell holds more grounds than fit in it');
    // The bottom of the bed, where the paper holds it, is not washed out.
    if (sim.tip[c] && sim.bedMass0[c] > 0) assert.ok(sim.bedMass[c] >= sim.bedMass0[c] * 0.999, 'the tip of the bed stays in place');
  }
  // Grounds carry heat and water with them; both ledgers still close.
  const h = s.heat;
  assert.ok(Math.abs((h.water + h.bed + h.equipment + h.air + h.lost) / (h.start + h.poured) - 1) < 1e-9, 'heat is conserved');
  assert.ok(Math.abs(s.inDripper + s.inServer + s.absorbed + s.spilled - s.poured) < 1e-6, 'water is conserved');

  // With erosion switched off the water lifts nothing; the bed only settles into a gap or two at the paper.
  // (Nor does the gas lift it: the bloom's dome is tested on its own.)
  const still = new Sim(v60Scene({ dose: 15 }), { h: 2.25 * mm, erosion: 0, dome: 0 });
  still.pouring = true; run(still, 6);
  let moved = 0;
  for (let c = 0; c < cells; c++) moved += Math.abs(still.bedMass[c] - still.bedMass0[c]);
  assert.ok(moved < 0.2e-3, `${(moved * 1e3).toFixed(3)} g of grounds moved`);
  assert.equal(still.stats().grounds.afloat, 0);
});

test('once the pool has drained, the bed and the water in it come to rest', () => {
  // Gas-free grounds: gassy ones go on doming and settling while they degas (tested on its own).
  const sim = new Sim(v60Scene({ dose: 15 }), { h: 2.25 * mm, co2Fresh: 0 });
  sim.pouring = true; run(sim, 8);
  sim.pouring = false; run(sim, 22);
  const s0 = sim.stats(), bed0 = Float64Array.from(sim.bedMass);
  assert.ok(s0.inDripper - s0.inBed < 0.1, `${(s0.inDripper - s0.inBed).toFixed(2)} g still standing on the bed`);
  // The water in the dripper is still: speeds are those in the pores, not just the flux.
  let fastest = 0, sum2 = 0, count = 0;
  run(sim, 6, () => {
    for (let p = 0; p < sim.n; p++) {
      if (region(sim, p) !== 0) continue;
      const c = ((sim.px[p] * sim.ih) | 0) + ((sim.py[p] * sim.ih) | 0) * sim.nx;
      const v = Math.hypot(sim.pvx[p], sim.pvy[p]) * sim.ipor[c];
      if (v > fastest) fastest = v;
      sum2 += v * v; count++;
    }
  });
  const rmsSpeed = Math.sqrt(sum2 / count);
  // (What is left is the drop hanging under the paper tip nudging the water just above it.)
  assert.ok(rmsSpeed < 2e-3, `water in the drained dripper moves at ${(rmsSpeed * 1e3).toFixed(2)} mm/s (rms)`);
  assert.ok(fastest < 0.05, `the fastest of it at ${(fastest * 1e3).toFixed(1)} mm/s`);
  const s1 = sim.stats();
  let moved = 0;
  for (let c = 0; c < bed0.length; c++) moved = Math.max(moved, Math.abs(sim.bedMass[c] - bed0[c]));
  assert.equal(moved, 0, 'the grounds stay where they are');
  assert.equal(s1.grounds.afloat, 0);
  assert.ok(s1.inServer - s0.inServer < 0.02, `${(s1.inServer - s0.inServer).toFixed(3)} g dripped in 6 s after draining`);
  // The pores are still full: the menisci carry the weight of the water.
  assert.ok(s1.inBed > 9, `${s1.inBed.toFixed(1)} g held in the pores`);
});

test('the kettle pours from any height, down to the surface of the bed', () => {
  const scene = v60Scene({ dose: 15 });
  const top = scene.bedTop();
  const fall = (height: number) => {
    const sim = new Sim(scene, { h: 2.25 * mm });
    sim.setKettle(sim.x0, top + height);
    assert.ok(Math.abs(sim.ky - (top + height)) < 1e-9, `spout at ${(sim.ky * 1e3).toFixed(1)} mm`);
    sim.pouring = true;
    let fastest = 0;
    run(sim, 5, () => { for (let p = 0; p < sim.n; p++) if (sim.pe[p] > 0) fastest = Math.max(fastest, -sim.pvy[p]); });
    sim.pouring = false; run(sim, 1);
    const s = sim.stats();
    assert.ok(Math.abs(s.poured - 5 * sim.flow) < 0.5, `poured ${s.poured.toFixed(1)} g`);
    assert.ok(Math.abs(s.inDripper + s.inServer + s.absorbed + s.spilled - s.poured) < 1e-6, 'water is conserved');
    assert.ok(s.spilled < 0.05, `spilled ${s.spilled} g`);
    return { fastest, v0: sim.flow * 1e-3 / (sim.rho * Math.PI * sim.streamR ** 2) };
  };
  // From 10 cm the stream arrives at free-fall speed; from the surface, at the speed it leaves the spout.
  const high = fall(100 * mm), low = fall(0);
  const expect = Math.sqrt(high.v0 ** 2 + 2 * 9.81 * 0.1);
  assert.ok(Math.abs(high.fastest / expect - 1) < 0.08, `lands at ${high.fastest.toFixed(2)} m/s from 10 cm, expected ${expect.toFixed(2)}`);
  // From 30 cm the spout is above the top of the scene. The stream comes in at the top
  // already moving, and lands as fast as if the whole fall had been followed.
  const sky = fall(300 * mm);
  const expectSky = Math.sqrt(sky.v0 ** 2 + 2 * 9.81 * 0.3);
  assert.ok(top + 300 * mm > scene.height, 'the spout is above the scene');
  assert.ok(Math.abs(sky.fastest / expectSky - 1) < 0.08, `lands at ${sky.fastest.toFixed(2)} m/s from 30 cm, expected ${expectSky.toFixed(2)}`);
  assert.ok(low.fastest < high.v0 * 1.15, `lands at ${low.fastest.toFixed(2)} m/s from the surface, spout speed ${low.v0.toFixed(2)}`);
  // Below the rim the spout cannot be pushed through the paper; above it, it goes where it is put.
  const sim = new Sim(scene, { h: 2.25 * mm });
  sim.setKettle(sim.x0 + 40 * mm, top + 10 * mm);
  assert.ok(sim.kr > 5 * mm && sim.kr < scene.coneRadius(sim.ky) - sim.streamR, `radius ${(sim.kr * 1e3).toFixed(1)} mm inside the paper`);
  sim.setKettle(sim.x0 + 40 * mm, scene.cone.yTop + 30 * mm);
  assert.ok(Math.abs(sim.kr - 40 * mm) < 1e-9);
});

test('water moving between the axis and the rim keeps its mass', () => {
  // A ring of water thrown inwards is split into smaller rings as it closes on
  // the axis, and merged again as it spreads back out.
  const scene = { width: 60 * mm, height: 300 * mm, sdf(x: number, y: number) { return Math.min(y - 8 * mm, 52 * mm - x); } };
  const sim = new Sim(scene, { h: 2 * mm });
  sim.fillRect(30 * mm, 8 * mm, 50 * mm, 20 * mm);
  const m0 = mass(sim), n0 = sim.n;
  let minN = n0, maxN = n0;
  run(sim, 1.5, () => { if (sim.n < minN) minN = sim.n; if (sim.n > maxN) maxN = sim.n; });
  assert.ok(Math.abs(mass(sim) / m0 - 1) < 1e-12, `mass drifted by ${(mass(sim) / m0 - 1).toExponential(2)}`);
  assert.ok(maxN > n0, 'rings were split on the way in');
  for (let p = 0; p < sim.n; p++) {
    assert.ok(sim.radius(p) >= 0, 'nothing crosses the axis');
    assert.ok(sim.pm[p] <= 2.6 * sim.targetMass(sim.radius(p)), 'no ring is left far too heavy for where it is');
  }
  // It ends as a disc filling the dish: depth = volume / area.
  run(sim, 3);
  const depth = percentile(Array.from(sim.py.subarray(0, sim.n)), 0.97) / 0.97 - 8 * mm / 0.97;
  const expected = m0 / 1000 / (Math.PI * (52 * mm) ** 2);
  assert.ok(Math.abs(depth / expected - 1) < 0.12, `depth ${(depth * 1000).toFixed(2)} mm vs ${(expected * 1000).toFixed(2)} mm`);
});

// A drop floating without gravity: surface tension alone decides what it does.
function floatingDrop(a: number, b: number) {
  const scene = { width: 30 * mm, height: 60 * mm, sdf() { return 1; } };
  const sim = new Sim(scene, { h: 1.5 * mm, gravity: 0 });
  const d = sim.h / 2, yc = 30 * mm;
  for (let y = yc - b + d / 2; y < yc + b; y += d) {
    for (let r = d / 2; r < a; r += d) {
      if ((r / a) ** 2 + ((y - yc) / b) ** 2 < 1) sim.addParticle(sim.xoff + r, y, 0, 0, 0, sim.rho * 2 * Math.PI * r * d * d);
    }
  }
  const m0 = mass(sim);
  // Width over height from the second moments: for an ellipsoid <r²> = 2a²/5 and <z²> = b²/5.
  const aspect = () => {
    let m = 0, zc = 0, r2 = 0, z2 = 0;
    for (let p = 0; p < sim.n; p++) { m += sim.pm[p]; zc += sim.pm[p] * sim.py[p]; }
    zc /= m;
    for (let p = 0; p < sim.n; p++) { r2 += sim.pm[p] * sim.radius(p) ** 2; z2 += sim.pm[p] * (sim.py[p] - zc) ** 2; }
    return Math.sqrt(r2 / 2 / z2);
  };
  return { sim, m0, aspect, R: Math.cbrt(3 * m0 / sim.rho / (4 * Math.PI)) };
}

test('surface tension holds a drop round at the Laplace pressure', () => {
  const { sim, m0, aspect, R } = floatingDrop(6 * mm, 6 * mm);
  let sum = 0, count = 0;
  run(sim, 0.4, () => {
    let p = 0;
    for (let n = 0; n < sim.nFluid; n++) p += sim.pressurePa(sim.fluidList[n]);
    if (sim.nFluid) { sum += p / sim.nFluid; count++; }
  });
  const laplace = 2 * sim.sigma / R;
  assert.ok(Math.abs(sum / count / laplace - 1) < 0.1, `pressure ${(sum / count).toFixed(1)} Pa vs 2σ/R = ${laplace.toFixed(1)} Pa`);
  assert.ok(Math.abs(aspect() - 1) < 0.12, `width / height ${aspect().toFixed(2)}`);
  assert.ok(Math.abs(mass(sim) / m0 - 1) < 1e-12, 'no water lost');
  assert.ok(rms(sim) < 0.02, `rms speed ${rms(sim)} m/s`);
});

test('a squashed drop springs back and overshoots, near the Rayleigh period', () => {
  const { sim, aspect, R } = floatingDrop(7.5 * mm, 4.8 * mm);
  const start = aspect();
  const crossings: number[] = [];
  let prev = start - 1, low = start;
  run(sim, 0.45, () => {
    const a = aspect() - 1;
    if (a * prev < 0) crossings.push(sim.time);
    if (a + 1 < low) low = a + 1;
    prev = a;
  });
  assert.ok(start > 1.4, `starts squashed (${start.toFixed(2)})`);
  assert.ok(low < 0.85, `overshoots to a tall drop (${low.toFixed(2)})`);
  assert.ok(crossings.length >= 3, `swings back and forth (${crossings.length} crossings)`);
  const period = 2 * (crossings[crossings.length - 1] - crossings[0]) / (crossings.length - 1);
  // Rayleigh's small-swing period; a swing this large runs somewhat slower.
  const rayleigh = 2 * Math.PI / Math.sqrt(8 * sim.sigma / (sim.rho * R ** 3));
  assert.ok(period > 0.9 * rayleigh && period < 1.5 * rayleigh, `period ${(period * 1000).toFixed(0)} ms vs ${(rayleigh * 1000).toFixed(0)} ms`);
});

test('hot water poured on cold grounds shares its heat and none goes missing', () => {
  const sim = new Sim(v60Scene({ dose: 15 }), { h: 2.25 * mm });
  sim.pouring = true;
  let coolest = 100;
  run(sim, 8);
  sim.pouring = false;
  run(sim, 12, () => { for (let p = 0; p < sim.n; p++) if (sim.pT[p] < coolest) coolest = sim.pT[p]; });
  const s = sim.stats(), h = s.heat;
  const now = h.water + h.bed + h.equipment + h.air + h.lost;
  assert.ok(Math.abs(now / (h.start + h.poured) - 1) < 1e-9, `heat ledger off by ${(now / (h.start + h.poured) - 1).toExponential(2)}`);
  // The bed started at room temperature and is now close to the water passing through it.
  assert.ok(s.bedTemp > 70 && s.bedTemp < 93, `bed at ${s.bedTemp.toFixed(1)} °C`);
  assert.ok(s.cupTemp > 60 && s.cupTemp < s.bedTemp, `cup at ${s.cupTemp.toFixed(1)} °C, bed at ${s.bedTemp.toFixed(1)} °C`);
  assert.ok(s.dripperTemp > 22.5 && s.serverTemp > 22.1, 'the dripper and server have warmed up');
  assert.ok(h.air > 0, 'some heat has gone to the room');
  assert.ok(coolest > 22 && coolest <= 93, `no water left the range between room and kettle (${coolest.toFixed(1)} °C)`);
});

test('cooler water drains more slowly and extracts less', () => {
  const brew = (kettleTemp: number) => {
    const sim = new Sim(v60Scene({ dose: 15 }), { h: 2.25 * mm, kettleTemp });
    const auto = new AutoBrew(sim);
    let last = 0, next = 0;
    while (sim.time < 420 && !auto.done) {
      const dt = sim.suggestDt();
      auto.update(dt); sim.step(dt);
      if (sim.time >= next) { next += 0.5; auto.observe(sim.stats(), sim.time - last); last = sim.time; }
    }
    const s = sim.stats();
    return { time: sim.time, ey: s.ey, cup: s.cupTemp };
  };
  const hot = brew(96), cool = brew(80);
  assert.ok(cool.time > hot.time + 4, `80 °C took ${cool.time.toFixed(0)} s, 96 °C took ${hot.time.toFixed(0)} s`);
  assert.ok(hot.ey > cool.ey + 0.01, `96 °C extracted ${(hot.ey * 100).toFixed(1)} %, 80 °C ${(cool.ey * 100).toFixed(1)} %`);
  assert.ok(hot.cup > cool.cup + 6, `cups at ${hot.cup.toFixed(1)} and ${cool.cup.toFixed(1)} °C`);
  assert.ok(hot.cup > 65 && hot.cup < 90, `cup at ${hot.cup.toFixed(1)} °C`);
});

test('a full recipe conserves mass and brews something plausible', () => {
  const sim = new Sim(v60Scene({ dose: 15 }), { h: 2.25 * mm });
  const auto = new AutoBrew(sim, { ratio: 15 });
  let last = 0, next = 0, firstDrip: number | null = null;
  // While the first pour drains: how often the stream from the paper holds an air hole open down the middle of the coffee in the server.
  const nx = sim.nx, floor = Math.round(11 * mm / sim.h), out = sim.pad + Math.round(18 * mm / sim.h);
  let watched = 0, holed = 0;
  while (sim.time < 320 && !auto.done) {
    const dt = sim.suggestDt();
    auto.update(dt);
    sim.step(dt);
    assert.ok(Number.isFinite(sim.vmax), 'velocities stay finite');
    if (sim.time > 50 && sim.time < 70) {
      let top = floor;
      while (sim.type[out + (top + 1) * nx] === FLUID) top++;
      let air = 0;
      for (let j = floor; j < top; j++) if (sim.type[sim.pad + j * nx] !== FLUID) air++;
      watched++; if (air > 0) holed++;
    }
    if (sim.time >= next) {
      next += 0.5;
      const s = sim.stats();
      auto.observe(s, sim.time - last); last = sim.time;
      if (firstDrip === null && s.inServer > 0.5) firstDrip = sim.time;
    }
  }
  const s = sim.stats();
  assert.ok(auto.done, 'the brew finishes');
  // Every gram poured is accounted for.
  const sum = s.inDripper + s.inServer + s.absorbed + s.spilled;
  assert.ok(Math.abs(sum - s.poured) < 1e-6, `poured ${s.poured} vs accounted ${sum}`);
  assert.ok(Math.abs(s.dose - 15) < 1e-6, `dose ${s.dose} g`);
  assert.ok(Math.abs(s.poured - 225) < 0.5, `poured ${s.poured.toFixed(1)} g`);
  assert.ok(s.spilled < 0.2, `spilled ${s.spilled} g`);
  // The bloom is soaked up before anything much reaches the server.
  assert.ok(firstDrip !== null && firstDrip > 5, `first drip at ${firstDrip} s`);
  // Grounds keep about twice their weight in water: soaked in, and held between them.
  assert.ok(Math.abs(s.held / s.dose - 2) < 0.25, `held ${(s.held / s.dose).toFixed(2)} g/g`);
  assert.ok(s.inDripper - s.inBed < 0.3, `${(s.inDripper - s.inBed).toFixed(2)} g left standing on the bed`);
  // Fines have moved to the paper and made the bed harder to drain.
  assert.ok(s.clog > 1.2 && s.clog < 3, `resistance at the paper ×${s.clog.toFixed(2)}`);
  const f = s.fines;
  assert.ok(Math.abs((f.loose + f.moving + f.atPaper + f.lost) / f.start - 1) < 1e-4, 'fines are conserved');
  assert.ok(sim.time > 130 && sim.time < 230, `brew time ${sim.time.toFixed(0)} s`);
  assert.ok(s.tds > 0.008 && s.tds < 0.022, `TDS ${(s.tds * 100).toFixed(2)} %`);
  assert.ok(s.ey > 0.12 && s.ey < 0.27, `extraction ${(s.ey * 100).toFixed(1)} %`);
  // The stream from the paper runs into the coffee below; the pool closes round it.
  assert.ok(watched > 1000 && holed / watched < 0.25, `air under the surface on the server's axis in ${(100 * holed / watched).toFixed(0)} % of steps`);
  // The server reads what it holds: surface height matches the grams in it.
  const ys = [];
  for (let p = 0; p < sim.n; p++) if (region(sim, p) === 1) ys.push(sim.py[p]);
  const depth = percentile(ys, 0.97) / 0.97 - 11 * mm / 0.97;
  const expected = s.inServer * 1e-6 / (Math.PI * (42 * mm) ** 2);
  assert.ok(Math.abs(depth / expected - 1) < 0.08, `server depth ${(depth * 1000).toFixed(1)} mm vs ${(expected * 1000).toFixed(1)} mm`);
});

test('a finer grind drains more slowly and extracts more', () => {
  const brew = (perm: number) => {
    const sim = new Sim(v60Scene(), { h: 2.25 * mm, perm });
    const auto = new AutoBrew(sim);
    let last = 0, next = 0;
    while (sim.time < 420 && !auto.done) {
      const dt = sim.suggestDt();
      auto.update(dt); sim.step(dt);
      if (sim.time >= next) { next += 0.5; auto.observe(sim.stats(), sim.time - last); last = sim.time; }
    }
    return { time: sim.time, ey: sim.stats().ey };
  };
  const fine = brew(3.3e-10), coarse = brew(9.5e-10);
  assert.ok(fine.time > coarse.time + 30, `fine ${fine.time.toFixed(0)} s vs coarse ${coarse.time.toFixed(0)} s`);
  assert.ok(fine.ey > coarse.ey + 0.02, `fine ${(fine.ey * 100).toFixed(1)} % vs coarse ${(coarse.ey * 100).toFixed(1)} %`);
});

test('fresh grounds bubble through the bloom, drain more slowly, and keep a slow trickle of gas after it', () => {
  const bloom = (roastDays: number) => {
    // No clumps or cracks: dry pockets soak up less and cracks let water through, which is not what this is about.
    const sim = new Sim(v60Scene(), { h: 2 * mm, roastDays, clumps: 0, cracks: 0 });
    const auto = new AutoBrew(sim);
    let peak = 0, at20 = 0;
    run(sim, 40, () => {
      auto.update(sim.lastDt);
      const s = sim.stats();
      if (s.co2.bubbles > peak) peak = s.co2.bubbles;
      if (!at20 && sim.time >= 20) at20 = s.inServer;
    });
    return { peak, at20, s: sim.stats() };
  };
  const fresh = bloom(3), stale = bloom(60);
  assert.ok(fresh.s.co2.start > 20 * stale.s.co2.start, `CO₂ ${fresh.s.co2.start.toFixed(0)} mg fresh, ${stale.s.co2.start.toFixed(1)} mg stale`);
  assert.ok(fresh.peak > 1, `fresh grounds hold ${fresh.peak.toFixed(1)} mL of bubbles at most`);
  assert.ok(fresh.at20 < 0.85 * stale.at20, `in the server at 20 s: ${fresh.at20.toFixed(1)} g fresh, ${stale.at20.toFixed(1)} g stale`);
  // The quick part is gone by the end of the bloom; the slow part, from inside the particles, is not.
  const left = fresh.s.co2.left / fresh.s.co2.start;
  assert.ok(left < 0.35 && left > 0.1, `${fresh.s.co2.left.toFixed(0)} of ${fresh.s.co2.start.toFixed(0)} mg left after the bloom`);
});

test('darker roasts fill a taller bed, hold more gas and give up their solubles faster', () => {
  const brew = (roast: RoastLevel) => {
    const scene = v60Scene();
    scene.setDose(15, ROASTS[roast].density);
    // No clumps: the gassier dark roast would have more dry pockets, which is tested on its own.
    const sim = new Sim(scene, { h: 2 * mm, roast, clumps: 0 });
    const auto = new AutoBrew(sim);
    run(sim, 50, () => { auto.update(sim.lastDt); });
    let left = 0;
    for (let c = 0; c < sim.sol.length; c++) left += sim.sol[c];
    return { depth: scene.bedDepth, dose: sim.doseMass, co2: sim.stats().co2.start, taken: 1 - left / (sim.maxYield * sim.doseMass) };
  };
  const nordic = brew('nordic'), dark = brew('dark');
  assert.ok(Math.abs(nordic.dose / dark.dose - 1) < 0.01, `doses ${nordic.dose * 1000} g and ${dark.dose * 1000} g`);
  assert.ok(dark.depth > 1.05 * nordic.depth, `bed ${(nordic.depth * 1000).toFixed(1)} mm Nordic, ${(dark.depth * 1000).toFixed(1)} mm dark`);
  assert.ok(dark.co2 > 1.5 * nordic.co2, `CO₂ ${nordic.co2.toFixed(0)} mg Nordic, ${dark.co2.toFixed(0)} mg dark`);
  assert.ok(dark.taken > 1.2 * nordic.taken, `after 50 s ${(nordic.taken * 100).toFixed(1)} % of the solubles out of Nordic, ${(dark.taken * 100).toFixed(1)} % out of dark`);
});

test('bubbles rise through the bed and leave only through its top, and no gas goes missing', () => {
  const sim = new Sim(v60Scene(), { h: 2 * mm, roastDays: 3 });
  const auto = new AutoBrew(sim);
  let atTop = 0, inside = 0, worst = 0;
  const up = sim.nx, prev = new Float32Array(sim.vent.length);
  run(sim, 30, () => {
    // The step just taken: new gas out of each cell is its vent less what it was, decayed.
    const fd = Math.exp(-sim.lastDt / sim.ventTau);
    for (let n = 0; n < sim.nBed; n++) {
      const c = sim.bedList[n], dv = sim.vent[c] - prev[c] * fd;
      if (dv > 0) { if (sim.bedCell[c + up]) inside += dv; else atTop += dv; }
    }
    prev.set(sim.vent);
    auto.update(sim.lastDt);
    const s = sim.stats().co2;
    worst = Math.max(worst, Math.abs(s.released - s.bubbles - s.vented) / Math.max(1e-9, s.released));
  });
  assert.ok(worst < 1e-9, `gas given off and gas accounted for differ by ${worst}`);
  assert.ok(atTop > 0 && inside < 0.01 * atTop, `${(inside * 1e6).toFixed(3)} mL left from inside the bed, ${(atTop * 1e6).toFixed(1)} mL from its top`);
  // Gas from below passes through the upper half on its way out, so that half holds more of it.
  let lo = 0, nl = 0, hi = 0, nh = 0;
  const mid = (sim.jLow + sim.jBedTop) / 2;
  for (let n = 0; n < sim.nBed; n++) {
    const c = sim.bedList[n];
    if (!sim.bedCell[c]) continue;
    if (Math.floor(c / sim.nx) < mid) { lo += sim.bub[c]; nl++; } else { hi += sim.bub[c]; nh++; }
  }
  assert.ok(hi / nh > lo / nl, `bubble share ${(lo / nl).toFixed(3)} below the middle, ${(hi / nh).toFixed(3)} above`);
});

test('bubbles push water out of the pores, so a fresh bloom stands higher above the bed', () => {
  const bloom = (gasPush: number) => {
    const sim = new Sim(v60Scene(), { h: 2 * mm, roastDays: 3, gasPush });
    const auto = new AutoBrew(sim);
    run(sim, 10, () => auto.update(sim.lastDt));
    return sim.stats();
  };
  const pushed = bloom(0.3), held = bloom(0);
  const pool = (s: ReturnType<Sim['stats']>) => s.inDripper - s.inBed;
  assert.ok(pool(pushed) > pool(held) + 1, `water above the bed at 10 s: ${pool(pushed).toFixed(1)} g pushed, ${pool(held).toFixed(1)} g held`);
  assert.ok(pushed.inBed < held.inBed - 1, `water in the pores at 10 s: ${pushed.inBed.toFixed(1)} g pushed, ${held.inBed.toFixed(1)} g held`);
  const lost = pushed.poured - pushed.inDripper - pushed.inServer - pushed.absorbed - pushed.spilled;
  assert.ok(Math.abs(lost) < 1e-3, `${lost.toFixed(4)} g of water unaccounted for`);
});

test('gas venting from a fresh bloom froths the pool and stirs up surface grounds, which settle back with none lost', () => {
  const bloom = (roastDays: number) => {
    const sim = new Sim(v60Scene(), { h: 2 * mm, roastDays });
    const auto = new AutoBrew(sim);
    let peak = 0, drained = NaN;
    run(sim, 40, () => {
      auto.update(sim.lastDt);
      const s = sim.stats();
      if (s.co2.froth > peak) peak = s.co2.froth;
      if (sim.time >= 38 && drained !== drained) drained = s.co2.froth;
    });
    return { ...sim.stats(), peak, drained };
  };
  const fresh = bloom(3), stale = bloom(60);
  // Froth stands on the bloom's pool and pops within seconds once the pool has gone.
  assert.ok(fresh.peak > 2, `froth up to ${fresh.peak.toFixed(2)} mm on fresh grounds`);
  assert.ok(stale.peak < 0.1 * fresh.peak, `froth up to ${stale.peak.toFixed(2)} mm on stale grounds, ${fresh.peak.toFixed(2)} mm on fresh`);
  assert.ok(fresh.drained < 0.1, `${fresh.drained.toFixed(2)} mm of froth left at 38 s, after the bloom has drained`);
  assert.ok(fresh.grounds.byGas > 0.1, `${fresh.grounds.byGas.toFixed(3)} g lifted by gas from fresh grounds`);
  assert.ok(stale.grounds.byGas < 0.2 * fresh.grounds.byGas, `${stale.grounds.byGas.toFixed(3)} g lifted by gas from stale grounds, ${fresh.grounds.byGas.toFixed(3)} g from fresh`);
  for (const s of [fresh, stale]) {
    const sum = s.grounds.bed + s.grounds.afloat + s.grounds.lost;
    assert.ok(Math.abs(sum - 15) < 1e-6, `grounds add up to ${sum.toFixed(6)} g`);
  }
});

test('fresh grounds clump into dry pockets that the bloom misses and later pours wet, giving up their gas then', () => {
  const brew = (roastDays: number, clumps: number, seconds: number) => {
    const sim = new Sim(v60Scene(), { h: 2 * mm, roastDays, clumps });
    const auto = new AutoBrew(sim);
    const at: Record<number, ReturnType<Sim['stats']>> = {};
    run(sim, seconds, () => {
      auto.update(sim.lastDt);
      for (const t of [40, 120]) if (!at[t] && sim.time >= t) at[t] = sim.stats();
    });
    return at;
  };
  const fresh = brew(3, 0.15, 120), smooth = brew(3, 0, 40), stale = brew(60, 0.15, 40);
  // A few cells the bloom cannot reach count as dry in every bed.
  const base = smooth[40].dry;
  assert.ok(fresh[40].dry > base + 0.02, `${(fresh[40].dry * 100).toFixed(1)} % of fresh grounds dry after the bloom, ${(base * 100).toFixed(1)} % without clumps`);
  assert.ok(stale[40].dry < base + 0.005, `${(stale[40].dry * 100).toFixed(1)} % of stale grounds dry after the bloom`);
  assert.ok(fresh[120].dry < base + 0.5 * (fresh[40].dry - base), `${(fresh[120].dry * 100).toFixed(1)} % still dry at 2 min`);
  // The pockets kept their gas through the bloom.
  assert.ok(fresh[40].co2.left > smooth[40].co2.left, `CO₂ left after the bloom: ${fresh[40].co2.left.toFixed(1)} mg with pockets, ${smooth[40].co2.left.toFixed(1)} mg without`);
  for (const s of [fresh[40], fresh[120]]) {
    const lost = s.poured - s.inDripper - s.inServer - s.absorbed - s.spilled;
    assert.ok(Math.abs(lost) < 1e-3, `${lost.toFixed(4)} g of water unaccounted for`);
  }
});

test('gas forced out of a fresh bloom cracks the bed, later pours channel through the cracks and extract less, and the cracks close', () => {
  const brew = (roastDays: number, cracks: number, full: boolean) => {
    // No clumps: their dry pockets change the bloom's gas, which is not what this is about.
    const sim = new Sim(v60Scene(), { h: 2 * mm, roastDays, cracks, clumps: 0 });
    const auto = new AutoBrew(sim);
    let peak = 0, atPour = 0, last = 0, next = 0;
    while (sim.time < (full ? 300 : 20) && !auto.done) {
      const dt = sim.suggestDt();
      auto.update(dt); sim.step(dt);
      if (sim.time >= next) {
        next += 0.5;
        const s = sim.stats();
        auto.observe(s, sim.time - last); last = sim.time;
        if (s.crack > peak) peak = s.crack;
        if (!atPour && s.poured > 46) atPour = s.crack;
      }
    }
    return { peak, atPour, s: sim.stats() };
  };
  const fresh = brew(3, 0.5, true), smooth = brew(3, 0, true), stale = brew(60, 0.5, false);
  assert.ok(fresh.peak > 0.05, `fresh bed ${(fresh.peak * 100).toFixed(1)} % cracked at most`);
  assert.ok(stale.peak < 0.1 * fresh.peak, `stale bed ${(stale.peak * 100).toFixed(2)} % cracked at most`);
  // The cracks outlast the bloom, into the first pour, and close by the end.
  assert.ok(fresh.atPour > 0.3 * fresh.peak, `${(fresh.atPour * 100).toFixed(1)} % cracked at the first pour`);
  assert.ok(fresh.s.crack < 0.15 * fresh.peak, `${(fresh.s.crack * 100).toFixed(2)} % cracked at the end`);
  assert.ok(fresh.s.ey < smooth.s.ey - 0.002, `EY ${(fresh.s.ey * 100).toFixed(2)} % cracked, ${(smooth.s.ey * 100).toFixed(2)} % not`);
  const lost = fresh.s.poured - fresh.s.inDripper - fresh.s.inServer - fresh.s.absorbed - fresh.s.spilled;
  assert.ok(Math.abs(lost) < 1e-3, `${lost.toFixed(4)} g of water unaccounted for`);
});

test('fresh grounds dome up during the bloom and settle flat again as the gas leaves', () => {
  // Height of the bed's surface above the paper, over the columns out to 12 mm from the axis.
  const surface = (sim: Sim): number => {
    let sum = 0, n = 0;
    for (let i = sim.pad; i < sim.pad + Math.round(12 * mm / sim.h); i++) {
      let top = -1;
      for (let j = sim.jLow; j < sim.ny; j++) if (sim.gMax[i + j * sim.nx] > 0 && sim.theta[i + j * sim.nx] > 0.05) top = j;
      if (top >= 0) { sum += (top - sim.jLow + Math.min(1, sim.theta[i + top * sim.nx])) * sim.h; n++; }
    }
    return sum / n;
  };
  const bloom = (roastDays: number) => {
    const sim = new Sim(v60Scene(), { h: 2 * mm, roastDays });
    const auto = new AutoBrew(sim);
    const s0 = surface(sim);
    let peak = -Infinity, late = 0;
    run(sim, 32, () => {
      auto.update(sim.lastDt);
      if (sim.time > 8 && sim.time < 22) peak = Math.max(peak, surface(sim) - s0);
      late = surface(sim) - s0;
    });
    return { peak, late };
  };
  const fresh = bloom(3), stale = bloom(60);
  assert.ok(fresh.peak > 2 * mm && fresh.peak > stale.peak + 2 * mm,
    `highest rise ${(fresh.peak / mm).toFixed(1)} mm fresh, ${(stale.peak / mm).toFixed(1)} mm stale`);
  assert.ok(fresh.late < 0.3 * fresh.peak, `${(fresh.late / mm).toFixed(1)} mm still up at 32 s, from ${(fresh.peak / mm).toFixed(1)} mm`);
});
