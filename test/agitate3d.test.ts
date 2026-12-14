// Stirring and swirling, in the 3D solver. Run with: npm test
import test from 'node:test';
import assert from 'node:assert/strict';
import { AutoBrew, v60Scene } from '../src/sim.ts';
import { Sim3D } from '../src/sim3d.ts';
import { mm, run, bedHeight } from './helpers3d.ts';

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
  // Bubbles held in the fresh bed slow the spin's decay: by 22 s, ten seconds after the stir, it is all but gone.
  run(sim, 22, () => {
    auto.update(sim.lastDt);
    if (sim.stirLeft > 0) { if (start < 0) start = sim.time; during = Math.max(during, spin()); }
  });
  assert.ok(start > 0, 'the stir starts once the bloom is poured');
  assert.ok(during > 1e-4, `${(during * 1e6).toFixed(0)} mm²/s of spin while stirring`);
  assert.ok(Math.abs(spin()) < 0.1 * during, `${(spin() * 1e6).toFixed(0)} mm²/s left at 22 s, from ${(during * 1e6).toFixed(0)}`);
  const s = sim.stats();
  const grounds = s.grounds.bed + s.grounds.afloat + s.grounds.lost;
  assert.ok(Math.abs(grounds - 15) < 1e-3, `${grounds.toFixed(4)} g of grounds`);
  const lost = s.poured - s.inDripper - s.inServer - s.absorbed - s.spilled;
  assert.ok(Math.abs(lost) < 1e-3, `${lost.toFixed(4)} g of water unaccounted for`);
});

test('3D: swirling the dripper after a pour held to one side spins the water and levels the hole the stream dug', () => {
  const pourThenSwirl = (seconds: number) => {
    const scene = v60Scene({ dose: 15 });
    // Stale grounds: gas venting from fresh ones stirs the surface up too, which is not what this is about.
    const sim = new Sim3D(scene, { h: 4 * mm, clumps: 0, roastDays: 60 });
    const off = 20 * mm;
    sim.setKettle(sim.x0 + off, scene.bedTop() + 100 * mm);
    sim.pouring = true;
    run(sim, 8);
    sim.pouring = false;
    if (seconds > 0) sim.swirl(seconds);
    // Angular momentum about the axis per kilogram of water, m²/s.
    const spin = (): number => {
      let l = 0, m = 0;
      for (let p = 0; p < sim.n; p++) {
        const x = sim.px[p] - sim.xoff, z = sim.pz[p] - sim.zoff;
        l += sim.pm[p] * (x * sim.pvz[p] - z * sim.pvx[p]); m += sim.pm[p];
      }
      return l / m;
    };
    let peak = 0;
    run(sim, 3, () => { peak = Math.max(peak, Math.abs(spin())); });
    run(sim, 4);
    // How much lower the bed is under where the stream landed than across the axis from it.
    return { hole: bedHeight(sim, -off, 0) - bedHeight(sim, off, 0), peak, end: Math.abs(spin()), s: sim.stats() };
  };
  const still = pourThenSwirl(0), swirled = pourThenSwirl(3);
  const um = (x: number) => (x * 1e6).toFixed(0);
  assert.ok(swirled.peak > 3 * still.peak, `spin ${um(swirled.peak)} mm²/s swirled, ${um(still.peak)} mm²/s not`);
  assert.ok(swirled.end < 0.1 * swirled.peak, `${um(swirled.end)} mm²/s of spin left 4 s after, from ${um(swirled.peak)}`);
  assert.ok(Math.abs(swirled.hole) < 0.5 * still.hole, `hole ${(swirled.hole / mm).toFixed(1)} mm deep swirled, ${(still.hole / mm).toFixed(1)} mm not`);
  for (const { s } of [still, swirled]) {
    assert.ok(Math.abs(s.grounds.bed + s.grounds.afloat + s.grounds.lost - 15) < 1e-6, 'grounds are conserved');
    assert.ok(Math.abs(s.inDripper + s.inServer + s.absorbed + s.spilled - s.poured) < 1e-6, 'water is conserved');
  }
});

test('3D: a recipe can swirl once the bloom is in, or once the last pour is', () => {
  for (const when of ['bloom', 'last'] as const) {
    const sim = new Sim3D(v60Scene(), { h: 4 * mm });
    // A short recipe: a 30 g bloom and 75 g in all, the second pour at 20 s.
    const auto = new AutoBrew(sim, { swirl: when, ratio: 5, bloomRatio: 2, bloomUntil: 10, secondAt: 20 });
    let started = -1, poured = 0;
    while (started < 0 && sim.time < 30) {
      sim.step(sim.suggestDt()); auto.update(sim.lastDt);
      if (sim.swirlLeft > 0) { started = sim.time; poured = sim.pouredMass * 1000; }
    }
    const bloom = 2 * sim.doseMass * 1000, all = 5 * sim.doseMass * 1000;
    assert.ok(started > 0, `${when}: the swirl started`);
    assert.ok(Math.abs(poured - (when === 'bloom' ? bloom : all)) < 1, `${when}: swirled with ${poured.toFixed(0)} g in`);
  }
});

test('3D: a fresh bloom accounts for every milligram of CO₂, and grounds the dome lifts stay part of the bed', () => {
  const sim = new Sim3D(v60Scene({ dose: 15 }), { h: 4 * mm, roastDays: 2 });
  const auto = new AutoBrew(sim);
  let stray = 0;
  run(sim, 45, () => {
    auto.update(sim.lastDt);
    for (let c = 0; c < sim.bedMass.length; c++) {
      if (sim.bedMass[c] > 0 && (((c % sim.sz) / sim.sy) | 0) > sim.jBedTop) stray = Math.max(stray, sim.bedMass[c]);
    }
  });
  assert.equal(stray, 0, `${(stray * 1e3).toFixed(3)} g of grounds above the bed's top row`);
  const c = sim.stats().co2;
  assert.ok(Math.abs(c.start - c.left - c.out) < 1e-6 * c.start, `CO₂: ${c.start.toFixed(3)} mg at the start, ${c.left.toFixed(3)} left, ${c.out.toFixed(3)} given off`);
  assert.ok(Math.abs(c.released - c.bubbles - c.vented) < 1e-6 * c.released, `bubbles: ${c.released.toFixed(3)} mL released, ${c.bubbles.toFixed(3)} held, ${c.vented.toFixed(3)} out`);
});
