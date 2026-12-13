// Shared by the axisymmetric solver's tests.
import type { Sim } from '../src/sim.ts';

export const mm = 1e-3;

export function run(sim: Sim, seconds: number, each?: () => void): void {
  const end = sim.time + seconds;
  while (sim.time < end) { sim.step(sim.suggestDt()); if (each) each(); }
}
export const rms = (sim: Sim): number => {
  let s = 0;
  for (let p = 0; p < sim.n; p++) s += sim.pvx[p] ** 2 + sim.pvy[p] ** 2;
  return Math.sqrt(s / Math.max(1, sim.n));
};
export const percentile = (arr: number[], q: number): number => arr.slice().sort((a, b) => a - b)[Math.floor(arr.length * q)];
export const mass = (sim: Sim): number => { let m = 0; for (let p = 0; p < sim.n; p++) m += sim.pm[p]; return m; };
export const region = (sim: Sim, p: number) => sim.scene.region!(sim.sceneX(p), sim.py[p]);
