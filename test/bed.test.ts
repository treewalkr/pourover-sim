// Dry pockets and cracks in a fresh bed, in the axisymmetric solver. Run with: npm test
import test from 'node:test';
import assert from 'node:assert/strict';
import { Sim, AutoBrew, v60Scene } from '../src/sim.ts';
import { mm, run } from './helpers.ts';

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
  // Through the second pour: long enough to see the channelling and the cracks closing, without a whole brew.
  const brew = (roastDays: number, cracks: number, seconds: number) => {
    // No clumps: their dry pockets change the bloom's gas, which is not what this is about.
    const sim = new Sim(v60Scene(), { h: 2 * mm, roastDays, cracks, clumps: 0 });
    const auto = new AutoBrew(sim);
    let peak = 0, atPour = 0, last = 0, next = 0;
    while (sim.time < seconds) {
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
    let left = 0;
    for (let c = 0; c < sim.sol.length; c++) left += sim.sol[c];
    return { peak, atPour, taken: 1 - left / (sim.maxYield * sim.doseMass), s: sim.stats() };
  };
  const fresh = brew(3, 0.5, 80), smooth = brew(3, 0, 80), stale = brew(60, 0.5, 20);
  assert.ok(fresh.peak > 0.05, `fresh bed ${(fresh.peak * 100).toFixed(1)} % cracked at most`);
  assert.ok(stale.peak < 0.1 * fresh.peak, `stale bed ${(stale.peak * 100).toFixed(2)} % cracked at most`);
  // The cracks outlast the bloom, into the first pour, and are closing by the second.
  assert.ok(fresh.atPour > 0.3 * fresh.peak, `${(fresh.atPour * 100).toFixed(1)} % cracked at the first pour`);
  assert.ok(fresh.s.crack < 0.4 * fresh.peak, `${(fresh.s.crack * 100).toFixed(2)} % cracked at 80 s`);
  // Water that runs through the cracks passes grounds by.
  assert.ok(fresh.taken < smooth.taken - 0.005, `solubles out of the grounds by 80 s: ${(fresh.taken * 100).toFixed(1)} % cracked, ${(smooth.taken * 100).toFixed(1)} % not`);
  const lost = fresh.s.poured - fresh.s.inDripper - fresh.s.inServer - fresh.s.absorbed - fresh.s.spilled;
  assert.ok(Math.abs(lost) < 1e-3, `${lost.toFixed(4)} g of water unaccounted for`);
});
