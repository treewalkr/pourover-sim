// Grind and roast in the axisymmetric solver. Run with: npm test
import test from 'node:test';
import assert from 'node:assert/strict';
import { Sim, AutoBrew, v60Scene, ROASTS, type RoastLevel } from '../src/sim.ts';
import { mm, run } from './helpers.ts';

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
