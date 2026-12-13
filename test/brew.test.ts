// Whole brews in the axisymmetric solver: water temperature, and a full recipe's balances. Run with: npm test
import test from 'node:test';
import assert from 'node:assert/strict';
import { Sim, AutoBrew, v60Scene, FLUID } from '../src/sim.ts';
import { mm, percentile, region } from './helpers.ts';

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
