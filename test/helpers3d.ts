// Shared by the 3D solver's tests.
import type { Sim3D } from '../src/sim3d.ts';

export const mm = 1e-3;

export function run(sim: Sim3D, seconds: number, each?: () => void): void {
  const end = sim.time + seconds;
  while (sim.time < end) { sim.step(sim.suggestDt()); if (each) each(); }
}
export const mass = (sim: Sim3D): number => { let m = 0; for (let p = 0; p < sim.n; p++) m += sim.pm[p]; return m; };
/** Height of the grounds (m) in the column of cells at (x, z) from the axis. */
export const bedHeight = (sim: Sim3D, x: number, z: number): number => {
  const i = Math.floor((x + sim.xoff) / sim.h), k = Math.floor((z + sim.zoff) / sim.h);
  let t = 0;
  for (let j = sim.jLow; j <= sim.jBedTop; j++) t += Math.min(1, sim.theta[i + j * sim.sy + k * sim.sz]);
  return t * sim.h;
};
