// Fresh grounds keep their gas past the bloom, and the first pour sets it going again. Run with: npm test
import test from 'node:test';
import assert from 'node:assert/strict';
import { Sim, AutoBrew, v60Scene } from '../src/sim.ts';
import { mm, run } from './helpers.ts';

test('fresh grounds keep bubbling until the first pour, and it sets them bubbling again', () => {
  const froth = (roastDays: number) => {
    const sim = new Sim(v60Scene(), { h: 2 * mm, roastDays });
    const auto = new AutoBrew(sim);
    let before = 0, n = 0, after = 0, next = 0;
    run(sim, 50, () => {
      auto.update(sim.lastDt);
      if (sim.time < next) return;
      next += 0.25;
      const f = sim.stats().co2.froth;
      if (sim.time >= 35 && sim.time < auto.bloomUntil) { before += f; n++; }
      if (sim.time > auto.bloomUntil) after = Math.max(after, f);
    });
    return { before: before / n, after };
  };
  const fresh = froth(3), stale = froth(60);
  assert.ok(fresh.before > 0.5 && stale.before < 0.1,
    `froth just before the first pour: ${fresh.before.toFixed(2)} mm fresh, ${stale.before.toFixed(2)} mm stale`);
  assert.ok(fresh.after > 2 * fresh.before,
    `froth ${fresh.before.toFixed(1)} mm before the first pour, up to ${fresh.after.toFixed(1)} mm after`);
});

test('gas held into the later pours slows the brew little and leaves the bed holding as much water', () => {
  // A gas state that lingers can choke the later pours and hold water out of the bed (pourover-physics found
  // as much fitting its own to measured brews), so fresh and stale grounds must brew alike apart from the bloom.
  const brew = (roastDays: number) => {
    const sim = new Sim(v60Scene({ dose: 15 }), { h: 2.25 * mm, roastDays });
    const auto = new AutoBrew(sim, { ratio: 15 });
    let last = 0, next = 0;
    while (sim.time < 320 && !auto.done) {
      const dt = sim.suggestDt();
      auto.update(dt); sim.step(dt);
      if (sim.time >= next) { next += 0.5; auto.observe(sim.stats(), sim.time - last); last = sim.time; }
    }
    return { time: sim.time, s: sim.stats() };
  };
  const fresh = brew(3), stale = brew(60);
  assert.ok(fresh.time < 1.1 * stale.time, `brew time ${fresh.time.toFixed(0)} s fresh, ${stale.time.toFixed(0)} s stale`);
  const held = (b: typeof fresh) => b.s.held / b.s.dose;
  assert.ok(Math.abs(held(fresh) - held(stale)) < 0.1, `held ${held(fresh).toFixed(2)} g/g fresh, ${held(stale).toFixed(2)} g/g stale`);
});
