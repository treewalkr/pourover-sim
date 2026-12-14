// The bloom's gas in the axisymmetric solver: bubbles, the water and grounds they push, froth, the dome. Run with: npm test
import test from 'node:test';
import assert from 'node:assert/strict';
import { Sim, AutoBrew, v60Scene } from '../src/sim.ts';
import { mm, run } from './helpers.ts';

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
  // Froth stands on the bloom's pool, and pops faster on the wet grounds once the pool has gone.
  assert.ok(fresh.peak > 2, `froth up to ${fresh.peak.toFixed(2)} mm on fresh grounds`);
  assert.ok(stale.peak < 0.1 * fresh.peak, `froth up to ${stale.peak.toFixed(2)} mm on stale grounds, ${fresh.peak.toFixed(2)} mm on fresh`);
  assert.ok(fresh.drained < 0.4 * fresh.peak, `${fresh.drained.toFixed(2)} mm of froth left at 38 s, after the bloom has drained, from ${fresh.peak.toFixed(2)} mm`);
  assert.ok(fresh.grounds.byGas > 0.1, `${fresh.grounds.byGas.toFixed(3)} g lifted by gas from fresh grounds`);
  assert.ok(stale.grounds.byGas < 0.2 * fresh.grounds.byGas, `${stale.grounds.byGas.toFixed(3)} g lifted by gas from stale grounds, ${fresh.grounds.byGas.toFixed(3)} g from fresh`);
  for (const s of [fresh, stale]) {
    const sum = s.grounds.bed + s.grounds.afloat + s.grounds.lost;
    assert.ok(Math.abs(sum - 15) < 1e-6, `grounds add up to ${sum.toFixed(6)} g`);
  }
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
    run(sim, 38, () => {
      auto.update(sim.lastDt);
      if (sim.time > 8 && sim.time < 22) peak = Math.max(peak, surface(sim) - s0);
      late = surface(sim) - s0;
    });
    return { peak, late };
  };
  const fresh = bloom(3), stale = bloom(60);
  assert.ok(fresh.peak > 2 * mm && fresh.peak > stale.peak + 2 * mm,
    `highest rise ${(fresh.peak / mm).toFixed(1)} mm fresh, ${(stale.peak / mm).toFixed(1)} mm stale`);
  assert.ok(fresh.late < 0.3 * fresh.peak, `${(fresh.late / mm).toFixed(1)} mm still up at 38 s, from ${(fresh.peak / mm).toFixed(1)} mm`);
});

test('a fresh bloom accounts for every milligram of CO₂, and grounds the dome lifts stay part of the bed', () => {
  // 2 days off roast: the dome lifts grounds out of the top row, and the pour lifts some into the water.
  const sim = new Sim(v60Scene(), { h: 2 * mm, roastDays: 2 });
  const auto = new AutoBrew(sim);
  let stray = 0;
  run(sim, 50, () => {
    auto.update(sim.lastDt);
    for (let c = 0; c < sim.bedMass.length; c++) {
      if (sim.bedMass[c] > 0 && ((c / sim.nx) | 0) > sim.jBedTop) stray = Math.max(stray, sim.bedMass[c]);
    }
  });
  assert.equal(stray, 0, `${(stray * 1e3).toFixed(3)} g of grounds above the bed's top row`);
  const c = sim.stats().co2;
  assert.ok(Math.abs(c.start - c.left - c.out) < 1e-6 * c.start, `CO₂: ${c.start.toFixed(3)} mg at the start, ${c.left.toFixed(3)} left, ${c.out.toFixed(3)} given off`);
  assert.ok(Math.abs(c.released - c.bubbles - c.vented) < 1e-6 * c.released, `bubbles: ${c.released.toFixed(3)} mL released, ${c.bubbles.toFixed(3)} held, ${c.vented.toFixed(3)} out`);
});
