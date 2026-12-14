/*
 * V60 pour-over fluid solver.
 *
 * Solves the incompressible Navier–Stokes equations with a free surface in
 * cylindrical coordinates (r, z), assuming the flow is the same all the way
 * round the dripper's axis (axisymmetric, no swirl):
 *
 *     du/dt + (u·∇)u = -∇p/ρ + ν∇²u + g - (ν/K)·u      (1/r)∂(r u_r)/∂r + ∂u_z/∂z = 0
 *
 * The grid covers one half of the cross-section, from the axis outwards. Every
 * particle is a ring of water around the axis and carries that ring's mass, so
 * the dripper and server hold real volumes: grams here are grams of the brew.
 *
 * - Advection: APIC particles (affine particle-in-cell) on a staggered MAC grid.
 * - Pressure:  variational cut-cell projection (sloped walls are not stair-stepped),
 *              solved with MIC(0)-preconditioned conjugate gradients.
 * - Surface:   surface tension as a pressure jump σκ across the free surface, with
 *              the curvature κ (both in the cross-section and around the axis)
 *              taken from a smoothed map of where the liquid is.
 * - Coffee bed: Darcy–Brinkman drag (ν/K)·u, treated implicitly inside the
 *              projection so the drain rate obeys Darcy's law for any time step.
 *              Water only has the pores between the grounds to move through,
 *              capillary suction pulls it into dry grounds and keeps a drained
 *              bed wet, soaked grounds swell and narrow the pores, and loose
 *              fines ride the flow down to the paper and choke it.
 * - Grounds:   the bed is a mass of grounds per cell, not a fixed zone. Fast
 *              water lifts grounds off its surface and carries them; they sink
 *              through the water, settle where it is calm, and slump down
 *              slopes steeper than they can stand at.
 * - Heat:      every particle carries a temperature. Water gives heat to the
 *              grounds, the dripper, the server and the air; a cooler bed is more
 *              viscous to flow through (ν rises as water cools) and extracts more slowly.
 * - Brewing:   dry grounds absorb water (bloom), and water passing through the
 *              bed picks up solubles with first-order kinetics, faster for a finer grind.
 *
 * No DOM access here: the same file runs in the browser and under Node.
 */

const AIR = 0 as const, FLUID = 1 as const, SOLID = 2 as const;
const TAN30 = Math.tan(Math.PI / 6);
const W_MIN = 0.01; // face fractions below this are treated as closed
const PAD = 2;      // ghost columns on the far side of the axis
const TWO_PI = 2 * Math.PI;
/** How dark the beans were roasted, lightest first. */
export type RoastLevel = 'nordic' | 'light' | 'omni' | 'medium' | 'mediumDark' | 'dark';
/**
 * What a roast level changes, relative to a medium roast. Darker beans are more
 * porous and brittle: they give up their solubles faster and a little more fully,
 * hold more CO₂ (up to a medium roast's), shatter into more fines and weigh less for their volume.
 */
export interface Roast {
  name: string;
  /** Extraction rate, × medium. */
  extract: number;
  /** Soluble share of the dose. */
  yield: number;
  /** CO₂, × medium. */
  co2: number;
  /** Loose fines, × medium. */
  fines: number;
  /** Bulk density of the grounds, kg/m³. */
  density: number;
}
// CO₂ by roast follows Wang & Lim 2014 (about 6 / 11 / 15 mg/g whole bean for light /
// medium / dark) and Smrke et al. 2018: light roasts hold far less, and though dark whole
// beans hold more than medium, ground fine they give off no more (about 5.5 mg/g for dark),
// as grinding loses the rest.
// Whether darker roasts extract faster is contested: TDS rises with roast at a fixed recipe
// (Rao, Fuller & Grim 2020, Foods 9:902), but in immersion light roasts extracted faster
// (Liang et al. 2024, Sci. Rep. 14:19298), so the spread in `extract` is kept mild.
// Where Nordic and Omni sit is a guess between the measured roasts.
export const ROASTS: Record<RoastLevel, Roast> = {
  nordic:     { name: 'Nordic',      extract: 0.85, yield: 0.255, co2: 0.40, fines: 0.80, density: 440 },
  light:      { name: 'Light',       extract: 0.90, yield: 0.265, co2: 0.50, fines: 0.88, density: 425 },
  omni:       { name: 'Omni',        extract: 0.95, yield: 0.272, co2: 0.70, fines: 0.94, density: 412 },
  medium:     { name: 'Medium',      extract: 1.00, yield: 0.280, co2: 1.00, fines: 1.00, density: 400 },
  mediumDark: { name: 'Medium-dark', extract: 1.06, yield: 0.287, co2: 1.00, fines: 1.10, density: 385 },
  dark:       { name: 'Dark',        extract: 1.12, yield: 0.295, co2: 1.00, fines: 1.22, density: 365 },
};
export const ROAST_ORDER: RoastLevel[] = ['nordic', 'light', 'omni', 'medium', 'mediumDark', 'dark'];

/** The fields of either solver that the roast level sets. */
export interface RoastTarget {
  roast: RoastLevel;
  roastBase: { kEx: number; co2Fresh: number; finesShare: number };
  kEx: number; maxYield: number; co2Fresh: number; finesShare: number; bulkDensity: number;
}
/**
 * Set the solver up for a roast level. The bed must be rebuilt afterwards, with the
 * scene's depth set for the new density: scene.setDose(grams, ROASTS[level].density).
 */
export function applyRoast(sim: RoastTarget, level: RoastLevel): void {
  const r = ROASTS[level], b = sim.roastBase;
  sim.roast = level;
  sim.kEx = b.kEx * r.extract;
  sim.maxYield = r.yield;
  sim.co2Fresh = b.co2Fresh * r.co2;
  sim.finesShare = b.finesShare * r.fines;
  sim.bulkDensity = r.density;
}

const PERM_REF = 5.2e-10; // m²: the medium grind that extraction rate and fines share are quoted for

/** Cell types on the grid. */
export type CellType = typeof AIR | typeof FLUID | typeof SOLID;

/** A thick line segment: one solid part of the equipment. */
export interface Capsule { ax: number; ay: number; bx: number; by: number; r: number; kind: CapsuleKind }
export type CapsuleKind = 'glass' | 'dripper' | 'paper';

/** The 60° paper cone, in metres from the scene's origin. */
export interface Cone { cx: number; rOut: number; rLip: number; yLip: number; rTop: number; tan: number; yOut: number; yTop: number }

/** The glass server under the dripper. */
export interface ServerShape { x0: number; x1: number; floor: number; rim: number }

/** Where the kettle's spout is, and how high it may go. */
export interface KettlePlace { x: number; y: number; minY: number; maxY: number }

export interface SceneOptions {
  /** Depth of the dry bed, m. */
  bedDepth?: number;
  /** Grams of coffee; sets the bed depth (at the bulk density of a medium roast). */
  dose?: number;
}

/** The brewing setup built by v60Scene(). */
export interface Scene {
  width: number;
  height: number;
  cx: number;
  tableY: number;
  server: ServerShape;
  cone: Cone;
  capsules: Capsule[];
  bedDepth: number;
  kettle: KettlePlace;
  sdf(x: number, y: number): number;
  coneRadius(y: number): number;
  inBed(x: number, y: number): boolean;
  bedTop(): number;
  holdsGrounds(x: number, y: number): boolean;
  region(x: number, y: number): 0 | 1 | 2;
  bedVolume(): number;
  setDose(grams: number, bulkDensity?: number): number;
}

/**
 * What the solver round the axis needs of a scene. A full Scene has it all; tests
 * build smaller ones (a box, a column of porous medium) with only some of the parts.
 */
export interface SimScene {
  width: number;
  height: number;
  /** Scene x of the axis (0 if left out). */
  cx?: number;
  sdf(x: number, y: number): number;
  inBed?(x: number, y: number): boolean;
  holdsGrounds?(x: number, y: number): boolean;
  region?(x: number, y: number): number;
  kettle?: { x: number; y: number };
  cone?: { yTop: number };
  coneRadius?(y: number): number;
  bedVolume?(): number;
}

export interface SimOptions {
  h?: number;
  gravity?: number;
  nu?: number;
  smag?: number;
  sigma?: number;
  wetting?: number;
  smoothPasses?: number;
  kappaBlur?: number;
  capCfl?: number;
  maxParticles?: number;
  cfl?: number;
  dtMax?: number;
  dtMin?: number;
  pcgMaxIter?: number;
  pcgTol?: number;
  pcgAbsTol?: number;
  separateEvery?: number;
  axisFill?: number;
  perm?: number;
  porosity?: number;
  swell?: number;
  absorbRatio?: number;
  capEntry?: number;
  capDry?: number;
  finesShare?: number;
  finesPickup?: number;
  clogGain?: number;
  erosion?: number;
  erodeSpeed?: number;
  loadMax?: number;
  groundsSettle?: number;
  cSat?: number;
  kEx?: number;
  kSurf?: number;
  kettleTemp?: number;
  ambient?: number;
  hAir?: number;
  hWall?: number;
  hOut?: number;
  extractEa?: number;
  /** Days since roasting; fresher coffee holds more CO₂. */
  roastDays?: number;
  /** CO₂ a fresh roast gives off when brewed, kg per kg of grounds. */
  co2Fresh?: number;
  /** s for wet grounds of the reference grind to give off 63 % of their CO₂, at refTemp. */
  gasTau?: number;
  /** J/mol: how much faster hotter grounds give off their CO₂. */
  gasEa?: number;
  /** How much of the bubbles' volume pushes water out of the pores, 0 to 1. */
  gasPush?: number;
  /** Share of the bed clumped into slow-wetting pockets, for just-roasted medium grounds; 0 for none. */
  clumps?: number;
  /** × longer a clump takes to wet. */
  clumpSlow?: number;
  /** How readily venting gas cracks the grounds it passes through, per pore volume of bubbles; 0 for no cracks. */
  cracks?: number;
  /** s for a crack to close up. */
  crackHeal?: number;
  /** How far below the bed's surface a spoon stir reaches, m. */
  stirDepth?: number;
  /** How fast the spoon moves, m/s. */
  stirSpeed?: number;
  /** Water a venting bubble's wake stirs, × the bubble's volume; 0 turns venting erosion off. */
  ventStir?: number;
  /** Seconds for froth to pop on standing water, and on wet grounds with none over them. */
  frothTau?: number;
  frothTauDry?: number;
  /** Roast level (default medium). Set the scene's dose for its density first. */
  roast?: RoastLevel;
  /** Share of their own volume by which bubbles push the grounds apart: the bloom's dome (0: none). */
  dome?: number;
  dripperC?: number;
  serverC?: number;
  flow?: number;
}

/** The dripper or the server, warming up as one lumped body. */
export interface Body { name: string; C: number; area: number; T: number }

/** Work arrays of the pressure solve, one slot per liquid cell plus a ghost. */
export interface SolverArrays {
  d: Float64Array; ax: Float64Array; ay: Float64Array; r: Float64Array; z: Float64Array; s: Float64Array;
  q: Float64Array; x: Float64Array; pre: Float64Array; pl: Float64Array; pd: Float64Array; pr: Float64Array;
  pu: Float64Array; axl: Float64Array; ayd: Float64Array; iw: Float64Array;
  iL: Int32Array; iR: Int32Array; iD: Int32Array; iU: Int32Array;
}

/** Particle arrays that separate() reorders by cell. */
type ParticleKey = 'px' | 'py' | 'pvx' | 'pvy' | 'c11' | 'c12' | 'c21' | 'c22' | 'pc' | 'pf' | 'pg' | 'pga' | 'pgs' | 'pe' | 'pjx' | 'pm' | 'pT';
type ParticleBuffers = Partial<Record<ParticleKey, Float32Array | Float64Array>> & { pcell?: Int32Array };

/** Pour in circles round the axis (3D solver only). */
export interface Circle { radius: number; period: number }

export interface AutoBrewOptions {
  ratio?: number;
  bloomRatio?: number;
  flow?: number;
  bloomUntil?: number;
  secondAt?: number;
  circle?: Circle | null;
  /** s to stir the bloom with a spoon, once it is poured; 0 for none. */
  stir?: number;
  /** Swirl the dripper once the bloom is poured (after any stir), or once the last pour is in (3D solver only). */
  swirl?: 'bloom' | 'last' | null;
  /** s to swirl for. */
  swirlFor?: number;
}

/** What AutoBrew drives: either solver. */
export interface BrewTarget {
  time: number;
  ky: number;
  x0: number;
  doseMass: number;
  pouredMass: number;
  flow: number;
  pouring: boolean;
  is3D?: boolean;
  scene: { kettle?: { y: number } | null };
  setKettle(x: number, y: number, radius?: number, z?: number): void;
  stir(seconds?: number): void;
  swirl?(seconds?: number): void;
}

/** Dynamic viscosity of water in Pa·s at T °C (Vogel fit, good from 0 to 100 °C). */
function waterViscosity(T: number): number { return 2.414e-5 * Math.pow(10, 247.8 / (T + 133.15)); }

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function capsuleDistance(x: number, y: number, c: Capsule): number {
  const abx = c.bx - c.ax, aby = c.by - c.ay;
  const apx = x - c.ax, apy = y - c.ay;
  let t = (apx * abx + apy * aby) / (abx * abx + aby * aby || 1e-30);
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const dx = apx - abx * t, dy = apy - aby * t;
  return Math.sqrt(dx * dx + dy * dy) - c.r;
}

/**
 * Geometry of the brewing setup, in metres, y up. Solids are capsules (thick
 * line segments) plus the table plane, which keeps the signed distance exact.
 */
function v60Scene(opt: SceneOptions = {}): Scene {
  const mm = 1e-3;
  const width = 180 * mm, height = 264 * mm;
  const cx = 90 * mm;
  const tableY = 7 * mm;

  const server: ServerShape = { x0: 48 * mm, x1: 132 * mm, floor: 11 * mm, rim: 92 * mm };
  // The 60° cone is the paper filter. The dripper wall carries it from the lip
  // (the hole in the dripper) upwards; below the lip the paper tip hangs free
  // and the brew leaves through its 4.4 mm opening.
  const cone: Cone = { cx, rOut: 2.2 * mm, rLip: 6 * mm, yLip: 97 * mm, rTop: 58 * mm, tan: TAN30, yOut: 0, yTop: 0 };
  cone.yOut = cone.yLip - (cone.rLip - cone.rOut) / TAN30;
  cone.yTop = cone.yLip + (cone.rTop - cone.rLip) / TAN30;

  const capsules: Capsule[] = [];
  const add = (ax: number, ay: number, bx: number, by: number, r: number, kind: CapsuleKind) => capsules.push({ ax, ay, bx, by, r, kind });

  // Server: floor and two walls of 3 mm glass.
  add(server.x0 - 1.5 * mm, 9 * mm, server.x1 + 1.5 * mm, 9 * mm, 2 * mm, 'glass');
  add(server.x0 - 1.5 * mm, 9 * mm, server.x0 - 1.5 * mm, server.rim, 1.5 * mm, 'glass');
  add(server.x1 + 1.5 * mm, 9 * mm, server.x1 + 1.5 * mm, server.rim, 1.5 * mm, 'glass');

  // Dripper cone: 3.5 mm walls whose inner faces sit on the 60° cone.
  const wr = 1.75 * mm, pr = 1.3 * mm;
  const nX = Math.cos(Math.PI / 6), nY = Math.sin(Math.PI / 6);
  for (const s of [-1, 1]) {
    add(cx + s * (cone.rLip + nX * wr), cone.yLip - nY * wr,
        cx + s * (cone.rTop + nX * wr), cone.yTop - nY * wr, wr, 'dripper');
    // Paper tip (solid to the flow; drawn as paper).
    add(cx + s * (cone.rOut + nX * pr), cone.yOut - nY * pr,
        cx + s * (cone.rLip + nX * pr), cone.yLip - nY * pr, pr, 'paper');
    // Base flange resting on the server rim.
    add(cx + s * 46 * mm, 95 * mm, cx + s * 9.8 * mm, 95 * mm, 2 * mm, 'dripper');
  }

  const scene: Scene = {
    width, height, cx, tableY, server, cone, capsules,
    bedDepth: opt.bedDepth ?? 43.7 * mm,
    kettle: { x: cx, y: cone.yTop + 44 * mm, minY: cone.yTop + 32 * mm, maxY: height - 10 * mm },
    sdf(x: number, y: number): number {
      let d = y - tableY;
      for (let i = 0; i < capsules.length; i++) {
        const c = capsuleDistance(x, y, capsules[i]);
        if (c < d) d = c;
      }
      return d;
    },
    coneRadius(y: number): number {
      return cone.rOut + (Math.min(y, cone.yTop) - cone.yOut) * TAN30;
    },
    inBed(x: number, y: number): boolean {
      if (y < cone.yOut - 0.5 * mm || y > cone.yOut + scene.bedDepth) return false;
      // The margin takes in the cells cut by the paper, but stops short of its outer face.
      return Math.abs(x - cx) < scene.coneRadius(y) + 1.5 * mm;
    },
    /** Height of the dry bed's surface. */
    bedTop(): number { return cone.yOut + scene.bedDepth; },
    /** Grounds can come to rest anywhere inside the paper, not outside the dripper. */
    holdsGrounds(x: number, y: number): boolean {
      return y < cone.yTop && Math.abs(x - cx) < scene.coneRadius(y) + 1.5 * mm;
    },
    /** 0: in or above the dripper, 1: in the server, 2: spilled elsewhere. */
    region(x: number, y: number): 0 | 1 | 2 {
      if (y >= cone.yOut - 1 * mm) {
        return Math.abs(x - cx) < scene.coneRadius(y) + 2 * mm ? 0 : 2;
      }
      return (x > server.x0 - 2 * mm && x < server.x1 + 2 * mm && y > server.floor - 1 * mm) ? 1 : 2;
    },
    /** Volume of the bed (m³): a cone frustum from the paper tip up to the bed surface. */
    bedVolume(): number {
      const L = scene.bedDepth, r0 = cone.rOut, r1 = r0 + L * TAN30;
      return Math.PI * L * (r0 * r0 + r0 * r1 + r1 * r1) / 3;
    },
    /** Set the bed depth that holds `grams` of grounds at the given bulk density. */
    setDose(grams: number, bulkDensity = 400): number {
      const want = grams * 1e-3 / bulkDensity;
      let lo = 1 * mm, hi = cone.yTop - cone.yOut - 20 * mm;
      for (let i = 0; i < 50; i++) {
        scene.bedDepth = 0.5 * (lo + hi);
        if (scene.bedVolume() < want) lo = scene.bedDepth; else hi = scene.bedDepth;
      }
      return scene.bedDepth;
    },
  };
  // 15 g of grounds unless a dose or an explicit bed depth is asked for.
  if (opt.dose || !opt.bedDepth) scene.setDose(opt.dose ?? 15);
  return scene;
}

class Sim {
  /** Never set here: tells this solver apart from Sim3D. */
  declare is3D?: false;
  declare scene: SimScene;
  declare h: number;
  declare ih: number;
  declare x0: number;
  declare xoff: number;
  declare pad: number;
  declare nx: number;
  declare ny: number;
  declare g: number;
  declare nu: number;
  declare rho: number;
  declare smag: number;
  declare ppc: number;
  declare maxPerCell: number;
  declare sigma: number;
  declare kappaMax: number;
  declare wetting: number;
  declare smoothPasses: number;
  declare kappaBlur: number;
  declare capCfl: number;
  declare maxP: number;
  declare cfl: number;
  declare dtMax: number;
  declare dtMin: number;
  declare pcgMaxIter: number;
  declare pcgTol: number;
  declare pcgAbsTol: number;
  declare separateEvery: number;
  declare rc: number;
  declare dMin: number;
  declare driftStart: number;
  declare driftK: number;
  declare sparseStart: number;
  declare sparseK: number;
  declare axisFill: number;
  declare perm: number;
  declare bulkDensity: number;
  declare porosity: number;
  declare swell: number;
  declare absorbRatio: number;
  declare absorbTau: number;
  declare capEntry: number;
  declare capDry: number;
  declare finesShare: number;
  declare finesPickup: number;
  declare finesSpeed: number;
  declare clogGain: number;
  declare clogDepth: number;
  declare erosion: number;
  declare erodeSpeed: number;
  declare loadMax: number;
  declare groundsSettle: number;
  declare groundsFall: number;
  declare groundsSlide: number;
  declare maxYield: number;
  declare cSat: number;
  declare kEx: number;
  declare kSurf: number;
  declare kMix: number;
  declare refTemp: number;
  declare kettleTemp: number;
  declare ambient: number;
  declare cw: number;
  declare cCoffee: number;
  declare hAir: number;
  declare hWall: number;
  declare hOut: number;
  declare tauBed: number;
  declare kMixT: number;
  declare extractEa: number;
  declare roastDays: number;
  declare roast: RoastLevel;
  declare roastBase: { kEx: number; co2Fresh: number; finesShare: number };
  declare co2Fresh: number;
  declare co2Age: number;
  declare gasTau: number;
  declare gasEa: number;
  declare knock: Float32Array;
  declare knockSpeed: number;
  declare knockDepth: number;
  declare knockTau: number;
  declare gasPush: number;
  declare bubbleRise: number;
  declare ventStir: number;
  declare groundsByGas: number;
  declare gasRise: number;
  declare ventTau: number;
  declare dome: number;
  declare domeFree: number;
  declare bubbleMax: number;
  declare bodies: Body[];
  declare kx: number;
  declare kr: number;
  declare ky: number;
  declare kyIn: number;
  declare flow: number;
  declare streamR: number;
  declare spoutAngle: number;
  declare pouring: boolean;
  declare u: Float64Array;
  declare v: Float64Array;
  declare mu: Float64Array;
  declare mv: Float64Array;
  declare wu: Float64Array;
  declare wv: Float64Array;
  declare cu: Float64Array;
  declare cv: Float64Array;
  declare tu: Float64Array;
  declare tv: Float64Array;
  declare validU: Uint8Array;
  declare validV: Uint8Array;
  declare phi: Float64Array;
  declare type: Uint8Array;
  declare solid: Uint8Array;
  declare cut: Uint8Array;
  declare conn: Uint8Array;
  declare open: Float32Array;
  declare cnt: Int32Array;
  declare dens: Float32Array;
  declare cf: Float32Array;
  declare cs: Float32Array;
  declare snr: Float32Array;
  declare snz: Float32Array;
  declare kap: Float32Array;
  declare kapOk: Uint8Array;
  declare pjump: Float64Array;
  declare eddy: Float32Array;
  declare airList: Int32Array;
  declare nAir: number;
  declare capSelf: Float64Array;
  declare capList: Int32Array;
  declare nCap: number;
  declare pStamp: Int32Array;
  declare ru: Float64Array;
  declare rv: Float64Array;
  declare fillNorm: Float64Array;
  declare p: Float64Array;
  declare fluidList: Int32Array;
  declare nFluid: number;
  declare cidx: Int32Array;
  declare sv: SolverArrays;
  declare gMax: Float64Array;
  declare bedMass: Float64Array;
  declare bedMass0: Float64Array;
  declare soaked: Float64Array;
  declare sol: Float64Array;
  declare fines: Float64Array;
  declare fines0: Float64Array;
  declare bedT: Float64Array;
  declare theta: Float32Array;
  declare bedCell: Uint8Array;
  declare wet: Float32Array;
  declare visc: Float32Array;
  declare slow: Float32Array;
  declare por: Float32Array;
  declare ipor: Float32Array;
  declare satNorm: Float32Array;
  declare tip: Uint8Array;
  declare gas: Float64Array;
  declare bub: Float32Array;
  declare gasStart: number;
  declare gasV: Float64Array;
  declare vent: Float32Array;
  declare froth: Float32Array;
  declare clump: Uint8Array;
  declare clumps: number;
  declare clumpSlow: number;
  declare crack: Float32Array;
  declare cracks: number;
  declare crackHeal: number;
  declare crackPerm: number;
  declare stirLeft: number;
  declare stirDepth: number;
  declare stirSpeed: number;
  declare stirTau: number;
  declare stirFloor: Int32Array;
  declare frothTop: Int32Array;
  declare frothTau: number;
  declare frothTauDry: number;
  declare gasReleased: number;
  declare gasOutMass: number;
  declare co2Kg0: number;
  declare gasVented: number;
  declare bedList: Int32Array;
  declare nBed: number;
  declare bufG: Float64Array;
  declare bufA: Float64Array;
  declare bufS: Float64Array;
  declare bufH: Float64Array;
  declare bufM: Float64Array;
  declare bufList: Int32Array;
  declare px: Float32Array;
  declare py: Float32Array;
  declare pvx: Float32Array;
  declare pvy: Float32Array;
  declare c11: Float32Array;
  declare c12: Float32Array;
  declare c21: Float32Array;
  declare c22: Float32Array;
  declare pc: Float32Array;
  declare pf: Float32Array;
  declare pg: Float64Array;
  declare pga: Float64Array;
  declare pgs: Float64Array;
  declare pm: Float64Array;
  declare pT: Float64Array;
  declare pe: Float32Array;
  declare pjx: Float32Array;
  declare ps: Float32Array;
  declare rowLo: Int32Array;
  declare rowHi: Int32Array;
  declare j0: number;
  declare j1: number;
  declare cellStart: Int32Array;
  declare sorted: Int32Array;
  declare pcell: Int32Array;
  declare bedAlpha: number;
  declare grind: number;
  declare doseMass: number;
  declare jLow: number;
  declare jTop0: number;
  declare bedFloor: number;
  declare jBedTop: number;
  declare finesAtPaper: number;
  declare groundsLost: number;
  declare n: number;
  declare time: number;
  declare steps: number;
  declare lastDt: number;
  declare vmax: number;
  declare pcgIters: number;
  declare emitAcc: number;
  declare emitSeq: number;
  declare emitSeq2: number;
  declare sinceSeparate: number;
  declare pouredMass: number;
  declare absorbedMass: number;
  declare lostMass: number;
  declare soluteLost: number;
  declare heatIn: number;
  declare heatToAir: number;
  declare heatLost: number;
  declare finesLost: number;
  declare rand: () => number;
  declare _spanLo: Int32Array | undefined;
  declare _spanHi: Int32Array | undefined;
  declare _back: ParticleBuffers | undefined;

  constructor(scene: SimScene, opt: SimOptions = {}) {
    this.scene = scene;
    const h = this.h = opt.h ?? 0.0015;
    this.ih = 1 / h;
    // Grid x runs outwards from the axis, which sits PAD cells in from the left edge.
    this.x0 = scene.cx ?? 0;           // scene x of the axis
    this.xoff = PAD * h;               // grid x of the axis
    this.pad = PAD;
    this.nx = Math.round((scene.width - this.x0) / h) + PAD;
    this.ny = Math.round(scene.height / h);

    // Fluid
    this.g = opt.gravity ?? 9.81;
    this.nu = opt.nu ?? 3.1e-7;        // water at ~93 °C, m²/s
    this.rho = 1000;
    this.smag = opt.smag ?? 0.17;      // Smagorinsky constant for the eddies the grid cannot see (0: none)
    this.ppc = 4;                      // particles per cell at rest density
    this.maxPerCell = 8;               // more than this and the lightest are merged
    this.sigma = opt.sigma ?? 0.060;   // surface tension of water at ~93 °C, N/m (0 switches it off)
    this.kappaMax = 1.5 / h;           // sharpest curvature the grid can carry
    this.wetting = opt.wetting ?? 0;   // 0: surface meets walls square on; 1: walls are fully wetted
    this.smoothPasses = opt.smoothPasses ?? 1;
    this.kappaBlur = opt.kappaBlur ?? 0;
    this.capCfl = opt.capCfl ?? 0.4;   // step limit as a fraction of the fastest capillary wave's period
    this.maxP = opt.maxParticles ?? 60000;

    // Numerics
    this.cfl = opt.cfl ?? 2.0;
    this.dtMax = opt.dtMax ?? 1.6 * h; // ~1.6 cells of travel for the fastest gravity wave (≈1 m/s)
    this.dtMin = opt.dtMin ?? 2e-4;
    this.pcgMaxIter = opt.pcgMaxIter ?? 80;
    this.pcgTol = opt.pcgTol ?? 1e-4;  // relative to the largest divergence in the step
    this.pcgAbsTol = opt.pcgAbsTol ?? 3e-5; // m/s of net outflow per cell
    this.separateEvery = opt.separateEvery ?? 0.005; // s of simulated time between separation passes
    this.rc = 0.1 * h;                 // particle–wall clearance
    this.dMin = 0.5 * h;               // particle separation: the rest lattice just touches
    this.driftStart = 1.10;            // density ratio above which crowded cells push outwards
    this.driftK = 0.25;
    this.sparseStart = 0.90;           // ...and below which buried, under-filled cells close up
    this.sparseK = 0.25;
    this.axisFill = opt.axisFill ?? 1; // how fast a pool closes round a thin stream on the axis, per cell of travel (0: it does not)

    // Coffee bed
    this.perm = opt.perm ?? PERM_REF;  // permeability K of the dry bed, m²
    this.bulkDensity = 400;            // ground coffee, kg/m³
    this.porosity = opt.porosity ?? 0.42; // share of the dry bed that is open space between the grounds
    this.swell = opt.swell ?? 0.07;    // how much soaked grounds grow, as a share of their own volume
    this.absorbRatio = opt.absorbRatio ?? 1.0; // g of water soaked into the grounds per g of coffee
    this.absorbTau = 0.12;             // s, wetting time constant
    // Capillary suction, in pascals. Dry coffee is slow to wet; once wetted it holds on to its water.
    this.capEntry = opt.capEntry ?? 1200; // what the wet bed can hold before air gets in (0 switches it off)
    this.capDry = opt.capDry ?? 400;      // what pulls water into grounds that are still dry
    // Fines: dust-sized grounds that the flow can carry. The paper stops them, and they choke it.
    this.finesShare = opt.finesShare ?? 0.03; // loose fines as a share of the dose, at the reference grind
    this.finesPickup = opt.finesPickup ?? 1.0; // share of a cell's fines picked up per metre of travel
    this.finesSpeed = 0.005;           // m/s; flow faster than this stirs up proportionally more
    this.clogGain = opt.clogGain ?? 40; // extra resistance at the paper per (fines there / dose)
    this.clogDepth = 6e-3;             // m of bed above the paper that the fines choke
    // Grounds on the move
    this.erosion = opt.erosion ?? 0.05;   // how readily fast water lifts grounds off the bed (0: the bed stays put)
    this.erodeSpeed = opt.erodeSpeed ?? 0.05; // m/s the water has to exceed to move them
    this.loadMax = opt.loadMax ?? 0.08; // most grounds a gram of water can carry, g
    this.groundsSettle = opt.groundsSettle ?? 0.01; // m/s that loose grounds sink through water
    this.groundsFall = 0.05;           // m/s that unsupported grounds drop
    this.groundsSlide = 0.03;          // m/s that grounds slip down a slope steeper than 45°
    this.maxYield = 0.28;              // soluble fraction of the dose
    this.cSat = opt.cSat ?? 0.09;      // solute mass fraction at which the water takes up no more (a fitted cap: coffee solubles do not truly saturate at 9 %)
    this.kEx = opt.kEx ?? 0.034;       // 1/s, extraction rate inside the bed at the reference grind
    this.kSurf = opt.kSurf ?? 0.3;     // 1/s, pickup by agitated water just above the bed
    this.kMix = 0.04;                  // solute exchange between touching particles

    // Heat. Temperatures in °C; the fluid's ν above is for water at refTemp.
    this.refTemp = 93;
    this.kettleTemp = opt.kettleTemp ?? 93;
    this.ambient = opt.ambient ?? 22;
    this.cw = 4186;                    // J/(kg K), water
    this.cCoffee = 1700;               // J/(kg K), ground coffee
    this.hAir = opt.hAir ?? 50;        // W/(m² K) from a free surface, evaporation included
    this.hWall = opt.hWall ?? 300;     // W/(m² K) between water and a wall it touches
    this.hOut = opt.hOut ?? 10;        // W/(m² K) from the outside of the equipment to the room
    this.tauBed = 0.3;                 // s for water and the grounds it passes to even out
    this.kMixT = 0.1;                  // heat exchange between touching particles
    this.extractEa = opt.extractEa ?? 25000; // J/mol: how strongly extraction slows as water cools
    // Bloom gas. Roasting leaves CO₂ in the grounds, less the longer ago it was; hot water drives it
    // out as bubbles. While they sit in the pores they hold water off the grounds and out of the way.
    this.roastDays = opt.roastDays ?? 14;
    this.co2Fresh = opt.co2Fresh ?? 0.007; // kg CO₂ per kg, just roasted and ground medium (Wang & Lim 2014, less 26–59 % lost grinding)
    this.co2Age = 14;                  // days for that to fall by a factor e (whole beans: a Weibull of scale 8–14 days, Wang & Lim 2014; this is the slow end)
    // The gas diffuses out of the particles: quickly at first, from near their faces, then ever more
    // slowly from deep inside them, with the big ones last. That is a Weibull release of shape 1/2,
    // 1 - exp(-sqrt(t / gasTau)), as fitted to ground coffee (shape 0.46–0.53, Wang & Lim 2014) and as
    // Fickian diffusion gives (shape ≤ 0.75, Papadopoulou et al. 2006), with gasTau scaling as the
    // particles' size squared. gasTau itself is set so the bloom lasts as brewers see it.
    this.gasTau = opt.gasTau ?? 8;     // s for wet grounds of the reference grind to give off 63 % of their gas, at refTemp
    // CO₂ diffuses through the grounds faster the hotter they are: 73.6 kJ/mol (Shimoni & Labuza 2000,
    // for dry ground coffee well below brewing heat; whole beans gave 29.7, Wang 2014). A bloom that
    // has cooled to 80 °C gives off its gas half as fast as when the next pour heats it back up.
    this.gasEa = opt.gasEa ?? 73600;
    this.gasPush = opt.gasPush ?? 0.3; // share of the bubbles' volume that pushes water out; the rest sits in pores the water has already left (set by eye)
    // Fresh grounds are slow to wet, and some of them clump into pockets that the water
    // runs past without soaking, so the bloom leaves them dry. The gas is what keeps water out, so the share follows it (set by eye).
    this.clumps = opt.clumps ?? 0.15;  // share of the bed in clumps, for just-roasted medium grounds
    this.clumpSlow = opt.clumpSlow ?? 1000;              // × longer a clump takes to wet
    // Gas forced through pores already full of bubbles cracks the bed open, and the cracks close
    // again as the grounds swell and settle. Water channels through them (set by eye). Bubbles are
    // not let through them any faster: that would vent the bloom before it could dome.
    this.cracks = opt.cracks ?? 0.02;    // crack opened per pore volume of bubbles forced through a full cell: about 11 % of a 3-day-old bloom at most
    this.crackHeal = opt.crackHeal ?? 60; // s for a crack to close
    this.crackPerm = 5;                  // × the bed's permeability through a fully cracked cell, less one
    // A spoon stirring the bloom: it reaches stirDepth into the bed and keeps everything there moving
    // at least at stirSpeed, so grounds lift and clumps break; bubbles, cracks and the water in the
    // pores are evened out within stirTau. Round the axis it cannot spin the water.
    // The fines it does not sweep loose any faster than the water would. Barista Hustle found a
    // stirred bloom gives up more during the bloom (2.3 g against 1.7 g of a 30 g dose, "Stirring
    // Strikes Back"), and with 15 g doses no significant difference in the cup ("Blooming
    // Marvellous"); a 10 mm stir here gives +1.2 points by 40 s and +0.9 in the cup. Depth and
    // speed are set by eye.
    this.stirLeft = 0;                   // s of stirring still to go
    this.stirDepth = opt.stirDepth ?? 0.01; // m below the bed's surface the spoon reaches
    this.stirSpeed = opt.stirSpeed ?? 0.1;  // m/s, twice what it takes to lift grounds
    this.stirTau = 0.3;                  // s
    // Where the pour lands hard, it shakes the bubbles held in the top of the bed loose, as a
    // spoon does, so the first pour after the bloom sets it bubbling again (set by eye).
    this.knockSpeed = this.erodeSpeed;   // m/s the water over the bed has to exceed
    this.knockDepth = 0.005;             // m into the bed it reaches
    this.knockTau = 0.5;                 // s for it to let the bubbles there out
    this.bubbleRise = 0.2;             // m/s, a millimetre bubble rising through clean water (Clift, Grace & Weber 1978); in coffee, whose surfactants make bubbles rise as rigid spheres, nearer 0.15
    this.ventStir = opt.ventStir ?? 5; // water stirred by a bubble's wake, × its volume (set by eye; 0: venting lifts nothing)
    this.frothTau = opt.frothTau ?? 8; // s for froth on standing water to pop (set by eye)
    this.frothTauDry = opt.frothTauDry ?? 5; // ...and on wet grounds with no water over them
    // Most bubbles stay caught between wet grounds, so the bed keeps bubbling until the next pour
    // and that pour, shaking them loose and heating the grounds back up, sets it going again (set by eye).
    this.gasRise = 0.001;              // m/s that bubbles work their way up through wet grounds
    this.ventTau = 0.5;                // s that the gas leaving the bed's surface is averaged over
    this.dome = opt.dome ?? 1;         // share of their own volume by which bubbles push the grounds apart (0: no dome)
    // With 3-day-old grounds the crust (grounds and froth) rises 8–9 mm at most. Nobody seems to have
    // measured it: brewing guides say 10–20 mm for very fresh coffee.
    this.domeFree = 0.1;               // share of the pore space bubbles fill before they start to push the grounds apart
    this.bubbleMax = 0.5;              // most of the pore space bubbles can hold before they burst out
    // Everything above is for a medium roast; the roast level scales some of it.
    this.roastBase = { kEx: this.kEx, co2Fresh: this.co2Fresh, finesShare: this.finesShare };
    applyRoast(this, opt.roast ?? 'medium');
    // The dripper and the server each warm up as one body (heat capacity in J/K, outer area in m²).
    this.bodies = [
      { name: 'dripper', C: opt.dripperC ?? 150, area: 0.021, T: this.ambient },
      { name: 'server', C: opt.serverC ?? 250, area: 0.029, T: this.ambient },
    ];

    // Kettle
    this.kx = scene.kettle ? scene.kettle.x : this.x0; // where the spout is drawn
    this.kr = Math.abs(this.kx - this.x0);              // radius of the circle it pours on
    this.ky = scene.kettle ? scene.kettle.y : scene.height * 0.85;
    this.kyIn = this.ky;               // where its stream enters the scene (lower than the spout if that is above the top)
    this.flow = opt.flow ?? 6;         // g/s
    this.streamR = 1.6e-3;             // radius of the stream leaving the spout
    this.spoutAngle = 0;
    this.pouring = false;

    this._alloc();
    this.buildGeometry();
    this.buildBed();
    this.reset();
  }

  _alloc() {
    const { nx, ny, maxP } = this;
    const N = nx * ny, NU = (nx + 1) * ny, NV = nx * (ny + 1);
    this.u = new Float64Array(NU); this.v = new Float64Array(NV);
    this.mu = new Float64Array(NU); this.mv = new Float64Array(NV);
    this.wu = new Float64Array(NU); this.wv = new Float64Array(NV);
    this.cu = new Float64Array(NU); this.cv = new Float64Array(NV);
    this.tu = new Float64Array(NU); this.tv = new Float64Array(NV);
    this.validU = new Uint8Array(NU); this.validV = new Uint8Array(NV);
    this.phi = new Float64Array((nx + 1) * (ny + 1));

    this.type = new Uint8Array(N);
    this.solid = new Uint8Array(N);
    this.cut = new Uint8Array(N);
    this.conn = new Uint8Array(N);
    this.open = new Float32Array(N);
    this.cnt = new Int32Array(N);
    this.dens = new Float32Array(N);
    // Surface tension: liquid fraction (raw and smoothed), surface normal, curvature, and its pressure jump.
    this.cf = new Float32Array(N); this.cs = new Float32Array(N);
    this.snr = new Float32Array(N); this.snz = new Float32Array(N);
    this.kap = new Float32Array(N); this.kapOk = new Uint8Array(N);
    this.pjump = new Float64Array(N);
    this.eddy = new Float32Array(N);     // viscosity of each cell, eddies included, as ν dt / h²
    this.airList = new Int32Array(N); this.nAir = 0;
    // Pressure the water had last step in the bed's cells that meet air: what their menisci have to carry.
    this.capSelf = new Float64Array(N); this.capList = new Int32Array(N); this.nCap = 0;
    this.pStamp = new Int32Array(N);
    // Radius of each column's faces and centres in cells, and 1 / (mass of a full cell).
    this.ru = new Float64Array(nx + 1); this.rv = new Float64Array(nx); this.fillNorm = new Float64Array(nx);
    for (let i = PAD; i <= nx; i++) this.ru[i] = i - PAD;
    for (let i = PAD; i < nx; i++) {
      this.rv[i] = i - PAD + 0.5;
      // The hat kernel over-counts the innermost column by 1/24 of a cell.
      this.fillNorm[i] = 1 / (TWO_PI * (i === PAD ? 0.5 + 1 / 48 : this.rv[i]));
    }

    this.p = new Float64Array(N);
    this.fluidList = new Int32Array(N);
    this.nFluid = 0;
    // Pressure solve works on liquid cells only, packed in row order. Slot nf
    // (one past the end) is a zero "ghost" that non-liquid neighbours point at.
    this.cidx = new Int32Array(N).fill(-1);
    const M = N + 1;
    const f64 = () => new Float64Array(M), i32 = () => new Int32Array(M);
    this.sv = { d: f64(), ax: f64(), ay: f64(), r: f64(), z: f64(), s: f64(), q: f64(), x: f64(), pre: f64(),
                pl: f64(), pd: f64(), pr: f64(), pu: f64(), axl: f64(), ayd: f64(), iw: f64(),
                iL: i32(), iR: i32(), iD: i32(), iU: i32() };

    // The coffee bed. Each cell keeps a mass of grounds, together with the water
    // soaked into them, the solubles they still hold and their loose fines.
    this.gMax = new Float64Array(N);     // kg of grounds the cell holds when packed (0: it cannot hold any)
    this.bedMass = new Float64Array(N); this.bedMass0 = new Float64Array(N); // kg of grounds now, and at the start
    this.soaked = new Float64Array(N);   // kg of water inside those grounds
    this.sol = new Float64Array(N);      // kg of solubles left in them
    this.fines = new Float64Array(N); this.fines0 = new Float64Array(N); // kg of loose fines
    this.bedT = new Float64Array(N);     // temperature of the grounds and the water they hold
    // ...and what follows from that, refreshed every step:
    this.theta = new Float32Array(N);    // how packed the cell is, 0 to 1
    this.bedCell = new Uint8Array(N);    // packed enough to count as bed (porous, wicking)
    this.wet = new Float32Array(N);      // how soaked its grounds are, 0 to 1
    this.visc = new Float32Array(N);     // drag relative to a dry, clean, packed bed at refTemp (0: no grounds)
    this.slow = new Float32Array(N).fill(1); // extra drag where the pores are only partly full of water
    this.por = new Float32Array(N).fill(1);  // open share of each cell: the bed's porosity, 1 elsewhere
    this.ipor = new Float32Array(N).fill(1);
    this.satNorm = new Float32Array(N);  // 1 / (what `dens` reads in a cell when everything around it is full)
    this.tip = new Uint8Array(N);        // cells just above the paper, where fines collect
    this.gas = new Float64Array(N);      // kg of CO₂ still in the grounds
    this.clump = new Uint8Array(N);      // 1 where the grounds are clumped and slow to wet
    this.crack = new Float32Array(N);    // how cracked the grounds are, 0 to 1
    this.bub = new Float32Array(N);      // share of the pore space taken by bubbles
    this.gasV = new Float64Array(N);     // m³ of bubbles in the pores
    this.vent = new Float32Array(N);     // m³ of gas that has left through the top of the cell, decaying over ventTau
    this.froth = new Float32Array(nx);   // m of froth standing on each ring
    this.stirFloor = new Int32Array(nx).fill(-1); // lowest row a spoon stir reaches, by ring
    this.knock = new Float32Array(nx);   // fastest water over the bed this step, by ring (m/s)
    this.frothTop = new Int32Array(nx).fill(-1);  // the top bed cell of each ring, this step
    this.bedList = new Int32Array(N); this.nBed = 0; // cells that hold any grounds
    // Grounds sinking out of one cell's water into the next cell down, on their way between particles.
    this.bufG = new Float64Array(N); this.bufA = new Float64Array(N); this.bufS = new Float64Array(N);
    this.bufH = new Float64Array(N); this.bufM = new Float64Array(N); this.bufList = new Int32Array(N);

    this.px = new Float32Array(maxP); this.py = new Float32Array(maxP);
    this.pvx = new Float32Array(maxP); this.pvy = new Float32Array(maxP);
    this.c11 = new Float32Array(maxP); this.c12 = new Float32Array(maxP);
    this.c21 = new Float32Array(maxP); this.c22 = new Float32Array(maxP);
    this.pc = new Float32Array(maxP);
    this.pf = new Float32Array(maxP);  // fines carried, as a share of the water's mass
    // Grounds carried along: their mass, the water soaked into them and the solubles they still hold (kg).
    this.pg = new Float64Array(maxP); this.pga = new Float64Array(maxP); this.pgs = new Float64Array(maxP);
    this.pm = new Float64Array(maxP);  // mass of the ring this particle stands for, kg
    this.pT = new Float64Array(maxP);  // temperature, °C
    this.pe = new Float32Array(maxP);  // > 0 while still falling from the spout (its energy at birth)
    this.pjx = new Float32Array(maxP); // where to draw it, from the axis, while it falls
    this.ps = new Float32Array(maxP);  // half the spacing it keeps from its neighbours

    // Per-row span of cells that can hold liquid this step, so grid passes skip empty space.
    this.rowLo = new Int32Array(ny); this.rowHi = new Int32Array(ny);
    this.j0 = 1; this.j1 = 0;

    this.cellStart = new Int32Array(N + 1);
    this.sorted = new Int32Array(maxP);
    this.pcell = new Int32Array(maxP);
  }

  /** Sample the solid signed distance on grid nodes and derive open face fractions. */
  buildGeometry() {
    const { nx, ny, h, scene, phi, wu, wv } = this;
    const nxn = nx + 1;
    for (let j = 0; j <= ny; j++) {
      for (let i = 0; i <= nx; i++) phi[i + j * nxn] = scene.sdf(this.x0 + Math.abs(i - PAD) * h, j * h);
    }
    const frac = (a: number, b: number): number => {
      if (a >= 0 && b >= 0) return 1;
      if (a < 0 && b < 0) return 0;
      const f = a >= 0 ? a / (a - b) : b / (b - a);
      return f < W_MIN ? 0 : f;
    };
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i <= nx; i++) wu[i + j * nxn] = frac(phi[i + j * nxn], phi[i + (j + 1) * nxn]);
    }
    for (let j = 0; j <= ny; j++) {
      for (let i = 0; i < nx; i++) wv[i + j * nx] = frac(phi[i + j * nxn], phi[i + 1 + j * nxn]);
    }
    // Cells with (almost) no open boundary are solid; close their faces so the
    // matrix and the classification agree. Two passes settle any knock-on cells.
    for (let pass = 0; pass < 2; pass++) {
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const c = i + j * nx, ku = i + j * nxn;
          const sum = wu[ku] + wu[ku + 1] + wv[c] + wv[c + nx];
          if (sum < 0.05) {
            this.solid[c] = 1;
            wu[ku] = wu[ku + 1] = wv[c] = wv[c + nx] = 0;
          } else {
            this.solid[c] = 0;
          }
          this.open[c] = Math.min(1, sum / 4);
          // Which neighbours this cell can see through an open face (left, right, down, up).
          this.conn[c] = (i > PAD && wu[ku] > 0.1 ? 1 : 0) | (i < nx - 1 && wu[ku + 1] > 0.1 ? 2 : 0) |
                         (j > 0 && wv[c] > 0.1 ? 4 : 0) | (j < ny - 1 && wv[c + nx] > 0.1 ? 8 : 0);
          this.cut[c] = !this.solid[c] && Math.min(wu[ku], wu[ku + 1], wv[c], wv[c + nx]) < 1 ? 1 : 0;
        }
      }
    }
  }

  /**
   * Lay the grounds out and work out what each cell could hold.
   *
   * The bed is not a fixed zone. Every cell above the paper keeps a mass of
   * grounds, anywhere from none to tightly packed, and everything that makes
   * a bed a bed (drag, pore space, suction, soaking, extraction) follows it.
   */
  buildBed() {
    const { nx, ny, h, scene, gMax, bedMass0, solid, cut } = this;
    const x0 = this.x0, N = nx * ny;
    const inBed = scene.inBed ? (i: number, y: number): boolean => i >= 0 && scene.inBed!(x0 + i * h, y) : (): boolean => false;
    this.bedAlpha = this.nu / this.perm;
    // Finer grounds have more surface for their weight (∝ 1/size, and K ∝ size²) and shed more fines.
    this.grind = Math.sqrt(PERM_REF / this.perm);
    gMax.fill(0); bedMass0.fill(0);
    let dose = 0, jLow = ny, jTop = 0;
    for (let j = 0; j < ny; j++) {
      for (let i = PAD; i < nx; i++) {
        const c = i + j * nx;
        if (solid[c]) continue;
        if (scene.holdsGrounds && !scene.holdsGrounds(x0 + (i - PAD + 0.5) * h, (j + 0.5) * h)) continue;
        // kg of grounds in the ring this cell stands for, less the part of it that is wall
        gMax[c] = this.bulkDensity * TWO_PI * this.rv[i] * h * h * h * this.open[c];
        if (inBed(i - PAD + 0.5, (j + 0.5) * h)) {
          bedMass0[c] = gMax[c]; dose += gMax[c];
          if (j < jLow) jLow = j;
          if (j > jTop) jTop = j;
        }
      }
    }
    // Pin the dose to the exact bed volume so it does not drift with grid resolution.
    const exact = scene.bedVolume ? scene.bedVolume() * this.bulkDensity : dose;
    const fix = dose > 0 ? exact / dose : 1;
    // The paper is under the lowest row of the bed: nothing rests below it.
    for (let c = 0; c < N; c++) { gMax[c] = c < jLow * nx ? 0 : gMax[c] * fix; bedMass0[c] *= fix; }
    // What the fill reading of a cell comes to when everything around it is
    // full: the particle kernel reaches a cell either way, and part of that may be wall.
    const ns = 8, d = 1 / ns;
    this.satNorm.fill(0); this.tip.fill(0); this.fines0.fill(0);
    for (let j = Math.max(1, jLow); j < ny - 1; j++) {
      for (let i = PAD; i < nx - 1; i++) {
        const c = i + j * nx;
        if (!(gMax[c] > 0)) continue;
        let walls = 0;
        for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) { const k = c + a + b * nx; walls += solid[k] + cut[k]; }
        let norm = this.fillNorm[i];
        if (walls) {
          let full = 0;
          for (let b = -ns; b < ns; b++) {
            const oy = (b + 0.5) * d, wy = 1 - Math.abs(oy);
            for (let a = -ns; a < ns; a++) {
              const ox = (a + 0.5) * d, r = i - PAD + 0.5 + ox;
              if (r > 0 && scene.sdf(x0 + r * h, (j + 0.5 + oy) * h) > 0) full += (1 - Math.abs(ox)) * wy * r;
            }
          }
          // (Slivers that are nearly all wall would turn one particle into a flood; they read low instead.)
          norm = Math.min(full > 0 ? 1 / (TWO_PI * full * d * d) : 0, 2.5 * norm);
        }
        this.satNorm[c] = norm;
        this.fines0[c] = this.finesShare * this.grind * bedMass0[c];
        this.tip[c] = (j - jLow) * h < this.clogDepth ? 1 : 0;
      }
    }
    this.doseMass = dose > 0 ? exact : 0; // kg
    this.jLow = jLow; this.jTop0 = jTop;
    this.bedFloor = jLow * h;             // the paper under the bed
    this._resetBed();
  }

  /** Put every ground back where it started, dry. */
  _resetBed() {
    const N = this.nx * this.ny;
    this.bedMass.set(this.bedMass0);
    this.soaked.fill(0);
    for (let c = 0; c < N; c++) this.sol[c] = this.maxYield * this.bedMass0[c];
    this.fines.set(this.fines0);
    const co2 = this.co2PerKg();
    this.co2Kg0 = co2;                 // kg/kg the grounds started with, which the release's progress is measured against
    this.gasStart = 0;
    for (let c = 0; c < N; c++) { this.gas[c] = co2 * this.bedMass0[c]; this.gasStart += this.gas[c]; }
    this.bub.fill(0); this.gasV.fill(0); this.vent.fill(0); this.froth.fill(0); this.crack.fill(0); this.knock.fill(0); this.stirLeft = 0;
    // The same pockets every run: a hash of the cell, against a share that falls as the gas goes.
    const share = this.clumps * Math.min(1, co2 / this.roastBase.co2Fresh);
    for (let c = 0; c < this.clump.length; c++) this.clump[c] = ((Math.imul(c + 1, 2654435761) >>> 0) / 4294967296) < share ? 1 : 0;
    this.gasReleased = 0; this.gasVented = 0; this.gasOutMass = 0;
    this.bedT.fill(this.ambient);
    this.theta.fill(0); this.bedCell.fill(0); this.wet.fill(0);
    this.por.fill(1); this.ipor.fill(1); this.visc.fill(0); this.slow.fill(1);
    this.bufG.fill(0); this.bufA.fill(0); this.bufS.fill(0); this.bufH.fill(0); this.bufM.fill(0);
    this.nBed = 0;
    this.jBedTop = this.jTop0;   // the highest row that has held grounds
    this.finesAtPaper = 0;
    this.groundsLost = 0; this.groundsByGas = 0;
    this.bedState(0);
  }

  /** Change the roast level. Rebuild the bed afterwards (see applyRoast). */
  setRoast(level: RoastLevel): void { applyRoast(this, level); }

  /** kg of CO₂ each kg of grounds gives off, for the roast age. A finer grind loses more of it while grinding, about 1.8× between coarse and fine. */
  co2PerKg(): number { return this.co2Fresh * Math.exp(-this.roastDays / this.co2Age) / this.grind; }

  /** Change the grind. The fines not yet washed out scale with it. */
  setPermeability(K: number) {
    this.perm = K;
    this.bedAlpha = this.nu / K;
    const grind = Math.sqrt(PERM_REF / K), f = grind / this.grind;
    this.grind = grind;
    for (let c = 0; c < this.fines.length; c++) { this.fines0[c] *= f; this.fines[c] *= f; }
  }

  reset() {
    this.n = 0;
    this.time = 0;
    this.steps = 0;
    this.lastDt = this.dtMax;
    this.vmax = 0;
    this.pcgIters = 0;
    this.emitAcc = 0;
    this.emitSeq = 0;
    this.emitSeq2 = 0;
    this.sinceSeparate = 0;
    this.pouredMass = 0;   // kg
    this.absorbedMass = 0;
    this.lostMass = 0;
    this.soluteLost = 0;
    // Heat ledger, in joules above 0 °C.
    this.heatIn = 0;       // carried in by water
    this.heatToAir = 0;    // given up to the room
    this.heatLost = 0;     // carried out of the domain by water
    this.finesLost = 0;    // kg of fines carried out of the domain
    for (const b of this.bodies) b.T = this.ambient;
    this.rand = mulberry32(0x5eed);
    this.u.fill(0); this.v.fill(0); this.p.fill(0);
    this.type.fill(AIR);
    this.cidx.fill(-1); this.nFluid = 0;
    this._resetBed();
  }

  /** Mass (kg) of a ring at radius r that fills one particle's share of a cell. */
  targetMass(r: number) {
    const h = this.h;
    return this.rho * TWO_PI * (r > 0.5 * h ? r : 0.5 * h) * h * h / this.ppc;
  }

  /** Distance of particle p from the axis, and its position in scene coordinates. */
  radius(p: number): number { return this.px[p] - this.xoff; }
  sceneX(p: number): number { return this.x0 + this.px[p] - this.xoff; }

  /**
   * Put the spout at scene position (x, y). It pours onto the circle of the
   * given radius around the axis; by default that is where the spout is.
   */
  setKettle(x: number, y: number, radius?: number, _z?: number) {
    const { h, scene } = this;
    const m = 4 * h + 2 * this.streamR;
    let rMax = (this.nx - PAD) * h - m;
    this.ky = Math.max(y, m);
    // A spout held above the top of the scene: the stream comes in there, at the speed its fall has given it.
    this.kyIn = Math.min(this.ky, scene.height - 2.5 * h);
    // Lowered into the dripper, the spout has to stay clear of the paper.
    if (scene.cone && this.ky < scene.cone.yTop) rMax = Math.min(rMax, Math.max(0, scene.coneRadius!(this.ky) - this.streamR - 3 * h));
    this.kx = Math.min(Math.max(x, this.x0 - rMax), this.x0 + rMax);
    this.kr = Math.min(radius ?? Math.abs(this.kx - this.x0), rMax);
  }

  /** x is the grid position (axis at this.xoff); mass defaults to the target for that radius. */
  addParticle(x: number, y: number, vx: number, vy: number, c: number, mass: number) {
    if (this.n >= this.maxP) return -1;
    const p = this.n++;
    this.px[p] = x; this.py[p] = y; this.pvx[p] = vx; this.pvy[p] = vy;
    this.c11[p] = this.c12[p] = this.c21[p] = this.c22[p] = 0;
    this.pc[p] = c || 0;
    this.pf[p] = 0;
    this.pg[p] = 0; this.pga[p] = 0; this.pgs[p] = 0;
    this.pm[p] = mass ?? this.targetMass(x - this.xoff);
    this.pT[p] = this.kettleTemp;
    this.pe[p] = 0; this.pjx[p] = 0;
    return p;
  }

  removeParticle(p: number) {
    const l = --this.n;
    if (p !== l) {
      this.px[p] = this.px[l]; this.py[p] = this.py[l];
      this.pvx[p] = this.pvx[l]; this.pvy[p] = this.pvy[l];
      this.c11[p] = this.c11[l]; this.c12[p] = this.c12[l];
      this.c21[p] = this.c21[l]; this.c22[p] = this.c22[l];
      this.pc[p] = this.pc[l]; this.pf[p] = this.pf[l];
      this.pg[p] = this.pg[l]; this.pga[p] = this.pga[l]; this.pgs[p] = this.pgs[l];
      this.pm[p] = this.pm[l]; this.pT[p] = this.pT[l]; this.pe[p] = this.pe[l]; this.pjx[p] = this.pjx[l];
    }
  }

  /** Seed still water between radii r0 and r1 on a jittered lattice (used by tests and presets). */
  fillRect(r0: number, y0: number, r1: number, y1: number, conc = 0, temp = this.kettleTemp) {
    const { h } = this;
    const d = h / 2;
    for (let y = y0 + d / 2; y < y1; y += d) {
      for (let r = r0 + d / 2; r < r1; r += d) {
        const jx = (this.rand() - 0.5) * d * 0.5, jy = (this.rand() - 0.5) * d * 0.5;
        if (this.scene.sdf(this.x0 + r + jx, y + jy) > this.rc) {
          // Inside the bed there is only the pore space to fill.
          const open = this.por[(((this.xoff + r + jx) * this.ih) | 0) + (((y + jy) * this.ih) | 0) * this.nx];
          const p = this.addParticle(this.xoff + r + jx, y + jy, 0, 0, conc, this.rho * TWO_PI * r * d * d * open);
          if (p >= 0) { this.pT[p] = temp; this.heatIn += this.pm[p] * this.cw * temp; }
        }
      }
    }
  }

  /**
   * Pour: release rings of water at the rate the flow demands. A spout held on
   * the axis gives a solid stream; one moved in a circle gives a thin sheet
   * around that circle, which is what a circling stream averages to.
   */
  emit(dt: number) {
    if (!this.pouring || this.flow <= 0) return;
    const { h, rho, xoff } = this;
    const a = this.streamR, area = Math.PI * a * a;
    const rate = this.flow * 1e-3;                 // kg/s
    const vOut = rate / (rho * area);
    // Free fall from the spout down to where the stream enters the scene speeds it up and thins it.
    const yIn = this.kyIn ?? this.ky, drop = this.ky - yIn;
    const v0 = drop > 0 ? Math.sqrt(vOut * vOut + 2 * this.g * drop) : vOut;
    const a2 = a * a * vOut / v0;
    this.emitAcc = Math.min(this.emitAcc + rate * dt, rate * 0.05);
    const kr = this.kr;
    let ri2 = 0, ro2 = a2;
    if (2 * kr * kr > a2) { const w = a2 / (2 * kr); ri2 = (kr - w / 2) ** 2; ro2 = (kr + w / 2) ** 2; }
    const mLine = rho * Math.PI * a2 * 0.5 * h;    // keeps the stream unbroken along its length
    const jit = Math.sqrt(a2) * 0.8;
    const jx0 = this.kx - this.x0;
    while (this.n < this.maxP) {
      const seq = (this.emitSeq + 0.6180339887498949) % 1;
      const r = Math.sqrt(ri2 + seq * (ro2 - ri2));
      const m = Math.min(this.targetMass(r), mLine);
      if (this.emitAcc < m) break;
      this.emitAcc -= m; this.emitSeq = seq;
      // What is still owed tells how long ago this ring left the spout, which spaces the stream evenly.
      const y = yIn - v0 * Math.min(dt, this.emitAcc / rate);
      const p = this.addParticle(xoff + r, y, 0, -v0, 0, m);
      this.pe[p] = 0.5 * v0 * v0 + this.g * y;
      this.emitSeq2 = (this.emitSeq2 + 0.7548776662466927) % 1;
      this.pjx[p] = jx0 + (2 * this.emitSeq2 - 1) * jit;
      this.pouredMass += m;
      this.heatIn += m * this.cw * this.kettleTemp;
    }
    if (v0 > this.vmax) this.vmax = v0;
  }

  /** Largest stable step for the current state. */
  suggestDt() {
    let dt = this.dtMax;
    const v = this.vmax + this.g * dt;
    if (v > 1e-9) dt = Math.min(dt, this.cfl * this.h / v);
    if (this.nu > 0) dt = Math.min(dt, 0.2 * this.h * this.h / this.nu);
    // Capillary waves one cell long must not outrun the step.
    if (this.sigma > 0) dt = Math.min(dt, this.capCfl * Math.sqrt(this.rho * this.h ** 3 / (TWO_PI * this.sigma)));
    return Math.max(dt, this.dtMin);
  }

  step(dt: number) {
    if (!(dt > 0)) dt = this.suggestDt();
    this.emit(dt);
    this.particlesToGrid();
    this.classify();
    this.surfaceTension();
    this.heatEquipment(dt);
    this.bedState(dt);
    this.applyForces(dt);
    this.project(dt);
    this.extrapolate(this.u, this.validU, this.nx + 1, 2);
    this.extrapolate(this.v, this.validV, this.nx, 2);
    this._axisGhosts();
    this.gridToParticles();
    this.advect(dt);
    if (this.stirLeft > 0) { this._stirMix(dt); this.stirLeft -= dt; }
    this.sinceSeparate += dt;
    if (this.sinceSeparate >= this.separateEvery) { this.separate(); this.sinceSeparate = 0; }
    else for (let p = 0; p < this.n; p++) this.collide(p);
    this.time += dt;
    this.lastDt = dt;
    this.steps++;
  }

  /** APIC transfer: particle momentum (with its affine field) onto the faces. */
  particlesToGrid() {
    const { nx, ih, h, n, px, py, pvx, pvy, c11, c12, c21, c22, pm, u, v, mu, mv, cnt, dens } = this;
    const nxu = nx + 1;
    const { ny, rowLo, rowHi, ipor } = this;
    const im = 1 / (this.rho * h * h * h); // masses in units of a cell of water
    u.fill(0); v.fill(0); mu.fill(0); mv.fill(0); cnt.fill(0); dens.fill(0);
    rowLo.fill(nx); rowHi.fill(-1);
    for (let p = 0; p < n; p++) {
      const gx = px[p] * ih, gy = py[p] * ih;
      const ci = gx | 0, cj = gy | 0;
      const m = pm[p] * im;
      cnt[ci + cj * nx]++;
      if (ci < rowLo[cj]) rowLo[cj] = ci;
      if (ci > rowHi[cj]) rowHi[cj] = ci;
      {
        // `dens` is how full the space is; in the bed a little water fills a lot of it.
        const md = m * ipor[ci + cj * nx];
        const fx = gx - 0.5, fy = gy - 0.5;
        const i0 = fx | 0, j0 = fy | 0, tx = fx - i0, ty = fy - j0, k = i0 + j0 * nx;
        dens[k] += md * (1 - tx) * (1 - ty); dens[k + 1] += md * tx * (1 - ty);
        dens[k + nx] += md * (1 - tx) * ty; dens[k + nx + 1] += md * tx * ty;
      }
      { // u faces sit at (i, j + 1/2)
        const fy = gy - 0.5;
        const i0 = gx | 0, j0 = fy | 0, tx = gx - i0, ty = fy - j0, k = i0 + j0 * nxu;
        const vx = pvx[p], a = c11[p] * h, b = c12[p] * h;
        const x0 = -tx * a, x1 = (1 - tx) * a, y0 = -ty * b, y1 = (1 - ty) * b;
        let w = m * (1 - tx) * (1 - ty); u[k] += w * (vx + x0 + y0); mu[k] += w;
        w = m * tx * (1 - ty); u[k + 1] += w * (vx + x1 + y0); mu[k + 1] += w;
        w = m * (1 - tx) * ty; u[k + nxu] += w * (vx + x0 + y1); mu[k + nxu] += w;
        w = m * tx * ty; u[k + nxu + 1] += w * (vx + x1 + y1); mu[k + nxu + 1] += w;
      }
      { // v faces sit at (i + 1/2, j)
        const fx = gx - 0.5;
        const i0 = fx | 0, j0 = gy | 0, tx = fx - i0, ty = gy - j0, k = i0 + j0 * nx;
        const vy = pvy[p], a = c21[p] * h, b = c22[p] * h;
        const x0 = -tx * a, x1 = (1 - tx) * a, y0 = -ty * b, y1 = (1 - ty) * b;
        let w = m * (1 - tx) * (1 - ty); v[k] += w * (vy + x0 + y0); mv[k] += w;
        w = m * tx * (1 - ty); v[k + 1] += w * (vy + x1 + y0); mv[k + 1] += w;
        w = m * (1 - tx) * ty; v[k + nx] += w * (vy + x0 + y1); mv[k + nx] += w;
        w = m * tx * ty; v[k + nx + 1] += w * (vy + x1 + y1); mv[k + nx + 1] += w;
      }
    }
    // What a particle beside the axis hands to the far side comes back mirrored.
    for (let j = 0; j <= ny; j++) {
      const g = PAD - 1 + j * nx;
      v[g + 1] += v[g]; mv[g + 1] += mv[g]; v[g] = 0; mv[g] = 0;
    }
    this._dilateSpans(4);
    for (let j = this.j0; j <= this.j1; j++) {
      const hi = rowHi[j];
      for (let i = rowLo[j]; i <= hi; i++) {
        const ku = i + j * nxu, kv = i + j * nx;
        if (mu[ku] > 1e-12) u[ku] /= mu[ku]; else u[ku] = 0;
        if (mv[kv] > 1e-12) v[kv] /= mv[kv]; else v[kv] = 0;
      }
      u[PAD + j * nxu] = 0; // nothing crosses the axis
    }
  }

  /** Mirror the velocity field across the axis so particles next to it sample it correctly. */
  _axisGhosts() {
    const { nx, ny, u, v } = this;
    const nxu = nx + 1;
    for (let j = 0; j < ny; j++) u[PAD + j * nxu] = 0;
    for (let j = 0; j <= ny; j++) { const g = PAD - 1 + j * nx; v[g] = v[g + 1]; }
  }

  /** Grow the occupied spans by m cells in every direction and clamp to the interior. */
  _dilateSpans(m: number): void {
    const { nx, ny, rowLo, rowHi } = this;
    const lo = this._spanLo || (this._spanLo = new Int32Array(ny));
    const hi = this._spanHi || (this._spanHi = new Int32Array(ny));
    lo.set(rowLo); hi.set(rowHi);
    let j0 = ny, j1 = -1;
    for (let j = 1; j < ny - 1; j++) {
      let a = nx, b = -1;
      const ja = Math.max(0, j - m), jb = Math.min(ny - 1, j + m);
      for (let jj = ja; jj <= jb; jj++) {
        if (lo[jj] < a) a = lo[jj];
        if (hi[jj] > b) b = hi[jj];
      }
      if (b >= a) {
        a = Math.max(PAD, a - m); b = Math.min(nx - 2, b + m);
        if (j < j0) j0 = j;
        j1 = j;
      }
      rowLo[j] = a; rowHi[j] = b;
    }
    rowLo[0] = nx; rowHi[0] = -1; rowLo[ny - 1] = nx; rowHi[ny - 1] = -1;
    this.j0 = j0; this.j1 = j1;
  }

  /** Decide which cells the pressure solve treats as liquid. */
  classify() {
    const { nx, type, solid, cut, cnt, wu, wv, p, rowLo, rowHi } = this;
    const nxu = nx + 1;
    type.fill(AIR);
    for (let j = this.j0; j <= this.j1; j++) {
      const hi = rowHi[j];
      for (let i = rowLo[j]; i <= hi; i++) {
        const c = i + j * nx;
        if (solid[c]) { type[c] = SOLID; continue; }
        let f = cnt[c] > 0;
        if (!f) {
          if (cut[c]) {
            // Slivers against a wall rarely hold a particle of their own; they
            // are wet whenever the liquid beside or above them is.
            const ku = i + j * nxu;
            f = (cnt[c - 1] > 0 && wu[ku] > 0) || (cnt[c + 1] > 0 && wu[ku + 1] > 0) ||
                (cnt[c + nx] > 0 && wv[c + nx] > 0);
          } else {
            // A lone empty cell under the surface is sampling noise, not a bubble. On the
            // axis, where a cell is a thin core that a few drops can leave empty, liquid
            // standing higher in the next column is enough: water closes over a hole that narrow.
            f = i === PAD ? cnt[c + 1] > 0 && (cnt[c + nx] > 0 || cnt[c + 1 + nx] > 0)
              : cnt[c + nx] > 0 && cnt[c - 1] > 0 && cnt[c + 1] > 0;
          }
        }
        if (f) type[c] = FLUID;
      }
    }
    // Cells that just dried out lose their pressure (it is also the warm start).
    const list = this.fluidList;
    for (let n = 0; n < this.nFluid; n++) { const c = list[n]; if (type[c] !== FLUID) p[c] = 0; }
  }

  /**
   * Curvature of the free surface, for the pressure jump σκ.
   *
   * The liquid fraction of each cell (from the particles) is carried into the
   * walls, so the surface meets them at a right angle, then smoothed. Its
   * gradient gives the outward normal n, and κ = ∇·n. In cylindrical
   * coordinates that is ∂n_r/∂r + ∂n_z/∂z for the bend seen in the
   * cross-section plus n_r / r for the bend around the axis.
   */
  surfaceTension() {
    if (!(this.sigma > 0)) return;
    const { nx, type, solid, cut, dens, fillNorm, cf, cs, snr, snz, kap, kapOk, rv, rowLo, rowHi } = this;
    const j0 = this.j0, j1 = this.j1;
    if (j1 < j0) return;
    // Two cells only see each other through an open face, so nothing is read
    // across a wall. Where there is no neighbour, a cell's own value stands in,
    // which makes the surface meet walls (and the axis) at a right angle.
    const conn = this.conn;
    cf.fill(0); cs.fill(0); kapOk.fill(0);

    // 1. Liquid fraction. Cells cut by a wall hold less than their share, which
    //    would read as a surface, so they take their neighbours' values instead.
    for (let j = j0; j <= j1; j++) {
      const hi = rowHi[j];
      for (let i = rowLo[j]; i <= hi; i++) {
        const c = i + j * nx;
        if (solid[c] || cut[c]) { cf[c] = -1; continue; }
        let f = dens[c] * fillNorm[i];
        if (f > 1) f = 1;
        // Well inside the liquid the particle count is noise, not shape.
        if (type[c] === FLUID && type[c - 1] !== AIR && type[c + 1] !== AIR && type[c - nx] !== AIR && type[c + nx] !== AIR) f = 1;
        cf[c] = f;
      }
    }
    for (let pass = 0; pass < 3; pass++) {
      for (let j = j0; j <= j1; j++) {
        const hi = rowHi[j];
        for (let i = rowLo[j]; i <= hi; i++) {
          const c = i + j * nx;
          if (cf[c] >= 0) { cs[c] = cf[c]; continue; }
          let sum = 0, n = 0, v;
          if ((conn[c] & 1)) { v = cf[c - 1]; if (v >= 0) { sum += v; n++; } }
          if ((conn[c] & 2)) { v = cf[c + 1]; if (v >= 0) { sum += v; n++; } }
          if ((conn[c] & 4)) { v = cf[c - nx]; if (v >= 0) { sum += v; n++; } }
          if ((conn[c] & 8)) { v = cf[c + nx]; if (v >= 0) { sum += v; n++; } }
          cs[c] = n ? sum / n : -1;
        }
      }
      for (let j = j0; j <= j1; j++) { const hi = rowHi[j]; for (let i = rowLo[j]; i <= hi; i++) { const c = i + j * nx; cf[c] = cs[c]; } }
    }
    // 2. Smooth: [1 2 1] / 4 across, then up and down.
    for (let pass = 0; pass < this.smoothPasses; pass++) {
      for (let j = j0; j <= j1; j++) {
        const hi = rowHi[j];
        for (let i = rowLo[j]; i <= hi; i++) {
          const c = i + j * nx, m = cf[c];
          if (m < 0) { cs[c] = -1; continue; }
          let l = m, r = m;
          if ((conn[c] & 1) && cf[c - 1] >= 0) l = cf[c - 1];
          if ((conn[c] & 2) && cf[c + 1] >= 0) r = cf[c + 1];
          cs[c] = 0.25 * (l + r) + 0.5 * m;
        }
      }
      for (let j = j0; j <= j1; j++) {
        const hi = rowHi[j];
        for (let i = rowLo[j]; i <= hi; i++) {
          const c = i + j * nx, m = cs[c];
          if (m < 0) { cf[c] = -1; continue; }
          let d = m, u = m;
          if ((conn[c] & 4) && cs[c - nx] >= 0) d = cs[c - nx];
          if ((conn[c] & 8) && cs[c + nx] >= 0) u = cs[c + nx];
          cf[c] = 0.25 * (d + u) + 0.5 * m;
        }
      }
    }
    // 3. Outward unit normal wherever the fraction changes.
    const wetting = this.wetting;
    for (let j = j0; j <= j1; j++) {
      const hi = rowHi[j];
      for (let i = rowLo[j]; i <= hi; i++) {
        const c = i + j * nx, m = cf[c];
        cs[c] = m;
        snr[c] = 0; snz[c] = 0; kapOk[c] = 0;
        if (m < 0) continue;
        // A wall counts as partly liquid, which pulls the surface along it the way
        // glass and wet paper do. The axis is not a wall: there the mirror image stands in.
        const mw = m > 0.02 ? m + wetting * (1 - m) : m;
        let l = i === PAD ? m : mw, r = mw, d = mw, u = mw;
        if ((conn[c] & 1) && cf[c - 1] >= 0) l = cf[c - 1];
        if ((conn[c] & 2) && cf[c + 1] >= 0) r = cf[c + 1];
        if ((conn[c] & 4) && cf[c - nx] >= 0) d = cf[c - nx];
        if ((conn[c] & 8) && cf[c + nx] >= 0) u = cf[c + nx];
        const gx = -0.5 * (r - l), gy = -0.5 * (u - d);
        const len = Math.sqrt(gx * gx + gy * gy);
        if (len > 0.02) { snr[c] = gx / len; snz[c] = gy / len; kapOk[c] = 1; }
      }
    }
    // 4. Curvature = divergence of the normal.
    const ih = this.ih, kMax = this.kappaMax;
    for (let j = j0; j <= j1; j++) {
      const hi = rowHi[j];
      for (let i = rowLo[j]; i <= hi; i++) {
        const c = i + j * nx;
        if (!kapOk[c]) { kap[c] = 0; continue; }
        const a = snr[c], b = snz[c];
        // Across the axis the normal's radial part changes sign.
        let l = i === PAD ? -a : a, r = a, d = b, u = b;
        if ((conn[c] & 1) && kapOk[c - 1]) l = snr[c - 1];
        if ((conn[c] & 2) && kapOk[c + 1]) r = snr[c + 1];
        if ((conn[c] & 4) && kapOk[c - nx]) d = snz[c - nx];
        if ((conn[c] & 8) && kapOk[c + nx]) u = snz[c + nx];
        const k = (0.5 * (r - l) + 0.5 * (u - d) + a / rv[i]) * ih;
        kap[c] = k > kMax ? kMax : k < -kMax ? -kMax : k;
      }
    }
    // 5. Even the curvature out along the surface; what is left of the particle noise would stir still water.
    for (let pass = 0; pass < this.kappaBlur; pass++) {
      for (let j = j0; j <= j1; j++) {
        const hi = rowHi[j];
        for (let i = rowLo[j]; i <= hi; i++) {
          const c = i + j * nx;
          if (!kapOk[c]) { cf[c] = 0; continue; }
          let sum = 2 * kap[c], w = 2;
          if ((conn[c] & 1) && kapOk[c - 1]) { sum += kap[c - 1]; w++; }
          if ((conn[c] & 2) && kapOk[c + 1]) { sum += kap[c + 1]; w++; }
          if ((conn[c] & 4) && kapOk[c - nx]) { sum += kap[c - nx]; w++; }
          if ((conn[c] & 8) && kapOk[c + nx]) { sum += kap[c + nx]; w++; }
          cf[c] = sum / w;
        }
      }
      for (let j = j0; j <= j1; j++) { const hi = rowHi[j]; for (let i = rowLo[j]; i <= hi; i++) { const c = i + j * nx; kap[c] = cf[c]; } }
    }
  }

  /** Heat that does not ride on the particles: the dripper and server lose warmth to the room. */
  heatEquipment(dt: number) {
    for (const b of this.bodies) {
      const q = this.hOut * b.area * (b.T - this.ambient) * dt;
      b.T -= q / b.C;
      this.heatToAir += q;
    }
  }

  /**
   * Where the bed is this step, how open each of its cells is and how hard it
   * is to flow through, relative to a dry, clean, packed bed at refTemp:
   *  - grounds take up room, 1 − φ of it when packed, and by Kozeny–Carman the
   *    drag goes as s² / (1 − s)³ with the solid share s, so loose grounds
   *    hardly resist while packed ones do;
   *  - soaked grounds swell into the pores;
   *  - water is more viscous in a cooler bed;
   *  - fines caught at the paper choke the bottom of the bed;
   *  - where the pores are only partly full, the water is left with thin, winding
   *    paths: its relative permeability falls off as the cube of how full they are.
   */
  bedState(dt = 0) {
    const { nx, ny, bedList, bedMass, gMax, soaked, bedT, theta, bedCell, visc, por, ipor, wet, tip, slow, dens, satNorm, bub, gasV, vent } = this;
    if (dt > 0 && this.g > 0) this.settleBed(dt);
    // Bubbles move up through the bed as it was last step.
    if (dt > 0) this._riseGas(dt);
    for (let n = 0; n < this.nBed; n++) {
      const c = bedList[n];
      theta[c] = 0; bedCell[c] = 0; wet[c] = 0; por[c] = 1; ipor[c] = 1; visc[c] = 0; slow[c] = 1;
      if (!(bedMass[c] > 0)) { bub[c] = 0; vent[c] = 0; }
    }
    const ref = 1 / waterViscosity(this.refTemp);
    const phi0 = this.porosity, s0 = 1 - phi0, swell = this.swell, ar = this.absorbRatio;
    const clog = this.clogFactor();
    const arrRef = 1 / (this.refTemp + 273.15);
    const gasK = dt * this.grind * this.grind / this.gasTau, co2 = this.co2Kg0, gasArr = this.gasEa / 8.314;
    const vBed = 1 / this.bulkDensity, bMax = this.bubbleMax;
    const crack = this.crack, heal = Math.exp(-dt / this.crackHeal), cp = this.crackPerm;
    let nBed = 0, top = this.jLow;
    const jTop = Math.min(ny - 1, this.jBedTop);
    for (let j = this.jLow; j <= jTop; j++) {
      for (let i = PAD; i < nx; i++) {
        const c = i + j * nx, G = bedMass[c];
        if (!(G > 0)) continue;
        top = j;
        this.frothTop[i] = c;
        const th = G / gMax[c], t1 = th < 1 ? th : 1;
        // Grounds that take up no water (absorbRatio 0) count as already soaked.
        const w = ar > 0 ? Math.min(1, soaked[c] / (ar * G)) : 1;
        const s = s0 * (1 + swell * w) * t1, phi = 1 - s;
        theta[c] = th; wet[c] = w; por[c] = phi; ipor[c] = 1 / phi;
        const a = phi0 / phi, b = s / s0;
        if (dt > 0) this._degas(c, w, th, gasK, co2, gasArr, arrRef);
        // Bubbles fill the pores up to bubbleMax; past that, or in loose grounds, they go on up.
        let sg = 0;
        const gv = gasV[c];
        if (gv > 0) {
          const pore = th >= 0.5 ? bMax * phi * gMax[c] * vBed : 0;
          if (gv > pore) { gasV[c] = pore; this._pushUp(c, gv - pore); }
          sg = th >= 0.5 ? bMax * gasV[c] / pore : 0;
        }
        bub[c] = sg;
        // Bubbles take up pore space, so the water they displace has to go elsewhere.
        if (sg > 0) { const pe = phi * (1 - this.gasPush * sg); por[c] = pe; ipor[c] = 1 / pe; }
        // Water's relative permeability falls as the cube of its share of the pores.
        const kr = (1 - sg) * (1 - sg) * (1 - sg);
        visc[c] = waterViscosity(bedT[c]) * ref * a * a * a * b * b * (tip[c] ? clog : 1) / (kr * (1 + cp * crack[c]));
        crack[c] *= heal;
        if (th >= 0.5) {
          bedCell[c] = 1;
          // The fill reading wanders by a tenth or so in a full bed, so only clearly emptier cells count.
          const fill = dens[c] * satNorm[c] * (1 / 0.75);
          // Grounds that are still dry are left out, so that the wetting front is not held back by its own leading edge.
          slow[c] = fill >= 1 || w < 0.5 ? 1 : fill > 0.25 ? 1 / (fill * fill * fill) : 64;
        }
        bedList[nBed++] = c;
      }
    }
    this.nBed = nBed;
    if (dt > 0 && this.stirLeft > 0) this._stirBed(dt);
    if (dt > 0) this._knockBed(dt);
    if (dt > 0) this._popFroth(dt);
    this.jBedTop = top;
  }

  /**
   * Wet grounds give off their CO₂. In packed grounds it gathers as bubbles in the
   * pores (see _riseGas); in loose grounds it goes straight up.
   */
  _degas(c: number, w: number, th: number, gasK: number, co2: number, gasArr: number, arrRef: number): void {
    const gas = this.gas, g = gas[c];
    if (!(g > 0 && w > 0)) return;
    const TK = this.bedT[c] + 273.15, f = w * Math.exp(gasArr * (arrRef - 1 / TK));
    // How far the release has got shows in the share of the gas left, g / g0 = exp(-L), and
    // L² goes up with the time the grounds have been wet, scaled by how hot they are.
    const g0 = co2 * this.bedMass[c], L = g < g0 ? -Math.log(g / g0) : 0;
    const left = g0 * Math.exp(-Math.sqrt(L * L + gasK * f));
    if (!(left < g)) return;
    const dg = g - left;
    gas[c] = left;
    // CO₂ at one atmosphere: ρ = p M / (R T).
    const dv = dg * (8.314 * TK / (101325 * 0.044));
    this.gasReleased += dv; this.gasOutMass += dg;
    if (th >= 0.5) this.gasV[c] += dv; else this._pushUp(c, dv);
  }

  /**
   * Gas that cell c has no room for goes straight up its column, into the first
   * packed cell with room, or out through the top of the bed. Cells above this
   * one have not been worked out yet this step, so their room is estimated from
   * the dry porosity; anything over is pushed on again when they are.
   */
  _pushUp(c: number, v: number): void {
    const { bedMass, gMax, gasV } = this, up = this.nx;
    const room0 = this.bubbleMax * this.porosity / this.bulkDensity;
    let last = c;
    this._crack(c, v);
    for (let a = c + up; a < gMax.length && gMax[a] > 0 && bedMass[a] >= 0.5 * gMax[a]; a += up) {
      last = a;
      const room = room0 * gMax[a] - gasV[a];
      // A cell already full of bubbles passes them all on, and is cracked by them.
      if (room <= 0) { this._crack(a, v); continue; }
      if (v <= room) { gasV[a] += v; return; }
      gasV[a] += room; v -= room;
      this._crack(a, v);
    }
    this.gasVented += v; this.vent[last] += v; this._froth(last, v);
  }

  /**
   * Bubbles work their way up at gasRise, one cell at most per step, into the
   * bed cell above while it has room for them. Where nothing but water or air
   * is above, they leave the bed: that is the only way out.
   */
  _riseGas(dt: number): void {
    const { bedList, bedCell, gasV, vent, por, bub, gMax } = this;
    const up = this.nx, f = Math.min(1, this.gasRise * dt * this.ih), fd = Math.exp(-dt / this.ventTau);
    const room0 = this.bubbleMax / this.bulkDensity;
    // Top rows first, so that nothing moves twice.
    for (let n = this.nBed - 1; n >= 0; n--) {
      const c = bedList[n];
      vent[c] *= fd;
      const gv = gasV[c];
      if (!(gv > 0)) continue;
      const a = c + up;
      let mv = gv * f;
      if (bedCell[a]) {
        const room = room0 * por[a] / (1 - this.gasPush * bub[a]) * gMax[a] - gasV[a];
        if (mv > room) mv = room > 0 ? room : 0;
        gasV[a] += mv;
      } else {
        this.gasVented += mv; vent[c] += mv; this._froth(c, mv);
      }
      gasV[c] = gv - mv;
    }
  }

  /**
   * Bubbles of volume v forced out of packed cell c, whose pores are already full of them,
   * push the grounds apart: a crack opens. Bubbles that find room as they go crack nothing.
   */
  _crack(c: number, v: number): void {
    const { gMax, bedMass, crack } = this;
    if (!(v > 0) || !(bedMass[c] >= 0.5 * gMax[c])) return;
    const q = v * this.bulkDensity / (this.bubbleMax * this.porosity * gMax[c]);
    crack[c] += (1 - crack[c]) * (1 - Math.exp(-this.cracks * q));
  }

  /**
   * Grounds with nothing under them drop, and grounds standing steeper than
   * 45° slip down to the side. That closes up loose layers, brings down
   * overhangs and gives a dug-out hole sloping sides.
   */
  settleBed(dt: number) {
    const { nx, bedList, bedMass, gMax, conn, gasV, tip } = this;
    const k = this.g / 9.81;
    const fall = Math.min(1, this.groundsFall * k * dt * this.ih), slide = Math.min(1, this.groundsSlide * k * dt * this.ih);
    const flip = this.steps & 1;
    // Bubbles small enough to sit in the pores leave the grounds be. Past domeFree of the pore
    // space they push the grounds apart, so the cell holds fewer of them than when packed;
    // what no longer fits is pushed up into the cell above. Top rows first.
    const kb = this.dome * this.bulkDensity, free = this.domeFree * this.porosity / this.bulkDensity;
    const cap = (c: number): number => {
      const x = gasV[c] - free * gMax[c];
      if (!(x > 0)) return gMax[c];
      const m = gMax[c] - kb * x, lo = 0.5 * gMax[c];
      return m > lo ? m : lo;
    };
    if (kb > 0) {
      for (let n = this.nBed - 1; n >= 0; n--) {
        const c = bedList[n], over = bedMass[c] - cap(c), a = c + nx;
        // Grounds in the point of the paper are wedged there.
        if (over > 1e-6 * gMax[c] && !tip[c] && (conn[c] & 8) && gMax[a] > 0) this._moveGrounds(c, a, Math.min(over, gMax[c] * fall));
      }
    }
    for (let n = 0; n < this.nBed; n++) {
      const c = bedList[n], G = bedMass[c];
      if (!(G > 0)) continue;
      const d = c - nx;
      if ((conn[c] & 4) && cap(d) - bedMass[d] > 1e-6 * gMax[d]) {
        this._moveGrounds(c, d, Math.min(G, gMax[c] * fall, cap(d) - bedMass[d]));
        continue;
      }
      for (let t = 0; t < 2; t++) {
        const right = (t ^ flip) === 1, sd = right ? c + 1 : c - 1, e = sd - nx;
        if (!(conn[c] & (right ? 2 : 1)) || !(conn[sd] & 4) || bedMass[sd] >= 0.5 * gMax[sd]) continue;
        const room = cap(e) - bedMass[e];
        if (room > 1e-6 * gMax[e]) { this._moveGrounds(c, e, Math.min(G, gMax[c] * slide, room)); break; }
      }
    }
  }

  /** Stir the top stirDepth of the bed and the water over it with a spoon, for the given seconds. */
  stir(seconds = 3): void { this.stirLeft = Math.max(this.stirLeft, seconds); }

  /**
   * The spoon's reach in each column of the bed, from its top cell down stirDepth: clumps there
   * break up, cracks close and bubbles are let out through the top.
   */
  _stirBed(dt: number): void {
    const { frothTop, stirFloor, gMax, clump, crack, gasV, vent } = this, up = this.nx;
    const nd = Math.max(1, Math.round(this.stirDepth * this.ih)), keep = Math.exp(-dt / this.stirTau), out = 1 - keep;
    for (let a = 0; a < frothTop.length; a++) {
      const t = frothTop[a];
      stirFloor[a] = -1;
      if (t < 0) continue;
      let c = t, n = 0, v = 0;
      for (; n < nd && c >= 0 && gMax[c] > 0; n++, c -= up) {
        clump[c] = 0; crack[c] *= keep;
        const dv = gasV[c] * out;
        gasV[c] -= dv; v += dv;
      }
      stirFloor[a] = ((t / this.nx) | 0) - n + 1;
      if (v > 0) { this.gasVented += v; vent[t] += v; this._froth(t, v); }
    }
  }

  /**
   * Where water ran over the bed faster than knockSpeed last step, the bubbles held in its top
   * knockDepth are let out through the top, within knockTau.
   */
  _knockBed(dt: number): void {
    const { frothTop, knock, gMax, gasV, vent } = this, up = this.nx;
    const nd = Math.max(1, Math.round(this.knockDepth * this.ih)), out = 1 - Math.exp(-dt / this.knockTau), v0 = this.knockSpeed;
    for (let a = 0; a < knock.length; a++) {
      const t = frothTop[a], kv = knock[a];
      knock[a] = 0;
      if (t < 0 || !(kv > v0)) continue;
      let v = 0;
      for (let c = t, n = 0; n < nd && c >= 0 && gMax[c] > 0; n++, c -= up) {
        const dv = gasV[c] * out;
        gasV[c] -= dv; v += dv;
      }
      if (v > 0) { this.gasVented += v; vent[t] += v; this._froth(t, v); }
    }
  }

  /** Water in the spoon's reach: what it holds and its heat are evened out within stirTau. */
  _stirMix(dt: number): void {
    const { n, px, py, pm, pc, pT, pg, pga, ih, stirFloor, cw, cCoffee } = this;
    const inReach = (p: number): boolean => {
      const a = (px[p] * ih) | 0;
      return stirFloor[a] >= 0 && ((py[p] * ih) | 0) >= stirFloor[a];
    };
    let M = 0, S = 0, C = 0, H = 0;
    for (let p = 0; p < n; p++) {
      if (!inReach(p)) continue;
      const q = pm[p] * cw + pg[p] * cCoffee + pga[p] * cw;
      M += pm[p]; S += pm[p] * pc[p]; C += q; H += q * pT[p];
    }
    if (!(M > 0)) return;
    const cm = S / M, Tm = H / C, f = 1 - Math.exp(-dt / this.stirTau);
    for (let p = 0; p < n; p++) {
      if (!inReach(p)) continue;
      pc[p] += (cm - pc[p]) * f; pT[p] += (Tm - pT[p]) * f;
    }
  }

  /** Froth pops: slowly on standing water, fast on bare grounds or paper. */
  _popFroth(dt: number): void {
    const { froth, frothTop, type } = this, up = this.nx;
    const fw = Math.exp(-dt / this.frothTau), fd = Math.exp(-dt / this.frothTauDry);
    for (let a = 0; a < froth.length; a++) {
      if (froth[a] > 0) {
        const t = frothTop[a];
        froth[a] = froth[a] < 1e-7 ? 0 : froth[a] * (t >= 0 && type[t + up] === FLUID ? fw : fd);
      }
      frothTop[a] = -1;
    }
  }

  /**
   * Gas leaving the top of bed cell c as v m³ of bubbles stands on the column as froth,
   * spread over the cell's top face, gMax / (bulkDensity h).
   */
  _froth(c: number, v: number): void {
    // Bubbles that come out under standing water, or through wet grounds, make froth; out of dry ones they just pop.
    // Wetness from what the grounds have soaked up, as `wet` may not be worked out for this cell yet this step.
    if (v > 0 && this.gMax[c] > 0 && (this.type[c + this.nx] === FLUID || this._wetNow(c) >= 0.5)) this.froth[c % this.nx] += v * this.bulkDensity * this.h / this.gMax[c];
  }

  /** How soaked cell c's grounds are, 0 to 1. */
  _wetNow(c: number): number {
    const G = this.bedMass[c], ar = this.absorbRatio;
    return ar > 0 ? (G > 0 ? Math.min(1, this.soaked[c] / (ar * G)) : 0) : 1;
  }

  /**
   * kg of CO₂ that leaves cell c's grounds straight into the water over them, as bubbles.
   * It makes no froth: the water that lifted the grounds is moving fast and breaks it up.
   */
  _gasOut(c: number, kg: number): void {
    if (!(kg > 0)) return;
    const dv = kg * (8.314 * (this.bedT[c] + 273.15) / (101325 * 0.044));
    this.gasOutMass += kg; this.gasReleased += dv; this.gasVented += dv;
  }

  /** A cell that has lost all its grounds lets its bubbles go. */
  _ventAll(c: number): void {
    const gv = this.gasV[c];
    if (gv > 0) { this.gasVented += gv; this.gasV[c] = 0; }
    this.vent[c] = 0;
  }

  /** Move m kg of grounds from cell a to cell b, with their share of what a's grounds hold. */
  _moveGrounds(a: number, b: number, m: number): void {
    const { bedMass, soaked, sol, fines, bedT, cw, cCoffee } = this;
    const G = bedMass[a];
    if (!(m > 0) || !(G > 0)) return;
    if (m > G * (1 - 1e-9)) m = G;
    const x = m / G, w = x * soaked[a], so = x * sol[a], f = x * fines[a];
    const cb = bedMass[b] * cCoffee + soaked[b] * cw, ca = m * cCoffee + w * cw;
    bedT[b] = (cb * bedT[b] + ca * bedT[a]) / (cb + ca);
    // The bed shifts as a whole, cracks and all.
    this.crack[b] = (bedMass[b] * this.crack[b] + m * this.crack[a]) / (bedMass[b] + m);
    bedMass[b] += m; soaked[b] += w; sol[b] += so; fines[b] += f;
    const gas = this.gas, gx = x * gas[a];
    gas[b] += gx;
    if (m === G) { bedMass[a] = 0; soaked[a] = 0; sol[a] = 0; fines[a] = 0; gas[a] = 0; this.bub[a] = 0; this.crack[a] = 0; this._ventAll(a); }
    else { bedMass[a] = G - m; soaked[a] -= w; sol[a] -= so; fines[a] -= f; gas[a] -= gx; }
    // Grounds the dome lifts into the row above the bed are still bed.
    const j = (b / this.nx) | 0;
    if (j > this.jBedTop) this.jBedTop = j;
  }

  /**
   * Grounds come to rest in cell c: g kg of them at temperature T, holding a kg
   * of water and s kg of solubles. A cell that is already packed passes them up.
   */
  _deposit(c: number, g: number, a: number, s: number, T: number): void {
    const { nx, bedMass, gMax, soaked, sol, bedT, cw, cCoffee } = this;
    const N = bedMass.length;
    let k = c;
    for (let t = 0; t < 8 && g > 0; t++) {
      const up = k + nx;
      const last = t === 7 || up >= N || !(gMax[up] > 0);
      const room = gMax[k] - bedMass[k];
      if (gMax[k] > 0 && (room > 0 || last)) {
        const x = last || g <= room ? 1 : room / g, m = g * x, w = a * x, so = s * x;
        const cb = bedMass[k] * cCoffee + soaked[k] * cw, ca = m * cCoffee + w * cw;
        bedT[k] = (cb * bedT[k] + ca * T) / (cb + ca);
        // Grounds settling out of the water are loose and fill in the cracks they land in.
        this.crack[k] *= bedMass[k] / (bedMass[k] + m);
        bedMass[k] += m; soaked[k] += w; sol[k] += so;
        g -= m; a -= w; s -= so;
        const j = (k / nx) | 0;
        if (j > this.jBedTop) this.jBedTop = j;
      }
      if (last) break;
      k = up;
    }
    // Nowhere to rest (below the paper, or outside the dripper): they are out of the brew.
    if (g > 0) { this.groundsLost += g; this.heatLost += (g * cCoffee + a * cw) * T; }
  }

  /** Fast water lifts up to `want` kg of grounds out of cell b and onto particle p. */
  _erode(p: number, b: number, want: number): void {
    const { bedMass, soaked, sol, fines, bedT, pm, pg, pga, pgs, pf, pT, cw, cCoffee } = this;
    const G = bedMass[b];
    let m = Math.min(want, this.loadMax * pm[p] - pg[p]);
    if (!(m > 0)) return;
    if (m > G * (1 - 1e-6)) m = G;
    const x = m / G, w = x * soaked[b], so = x * sol[b], f = x * fines[b];
    const cp = pm[p] * cw + pg[p] * cCoffee + pga[p] * cw, ca = m * cCoffee + w * cw;
    pT[p] = (cp * pT[p] + ca * bedT[b]) / (cp + ca);
    // Grounds stirred up into the water give off what gas they had left, there and then.
    this._gasOut(b, x * this.gas[b]);
    if (m === G) { bedMass[b] = 0; soaked[b] = 0; sol[b] = 0; fines[b] = 0; this.gas[b] = 0; this.bub[b] = 0; this.crack[b] = 0; this._ventAll(b); }
    else { bedMass[b] = G - m; soaked[b] -= w; sol[b] -= so; fines[b] -= f; this.gas[b] *= 1 - x; }
    // Being stirred up shakes the loose fines out into the water.
    pg[p] += m; pga[p] += w; pgs[p] += so; pf[p] += f / pm[p];
  }

  /** How many times harder the bottom of the bed is to flow through, for the fines caught there. */
  clogFactor() {
    return this.doseMass > 0 ? Math.min(8, 1 + this.clogGain * this.finesAtPaper / this.doseMass) : 1;
  }

  /** Gravity and (explicit) viscous diffusion on the faces that carry liquid. */
  applyForces(dt: number) {
    const { nx, type, v, u, mu, mv, tu, tv, rowLo, rowHi } = this;
    const nxu = nx + 1;
    const gdt = this.g * dt;
    const j0 = this.j0, j1 = this.j1;
    for (let j = j0; j <= j1; j++) {
      const hi = rowHi[j];
      for (let i = rowLo[j]; i <= hi; i++) {
        const k = i + j * nx;
        if (mv[k] > 0 || type[k] === FLUID || type[k - nx] === FLUID) v[k] -= gdt;
      }
    }
    // ∇²u in cylindrical coordinates: the radial part is (1/r) ∂/∂r (r ∂u/∂r),
    // and the radial velocity also loses u/r².
    const kv0 = Math.min(0.2, this.nu * dt * this.ih * this.ih);
    if (kv0 <= 0) return;
    const { ru, rv, eddy, visc } = this;
    tu.set(u); tv.set(v);
    // Eddies smaller than a cell mix momentum where the flow is sheared hard, as in a
    // stream plunging into a pool (Smagorinsky: ν_t = (C h)² |S|, with S the rate of strain).
    const cs2 = this.smag * this.smag * dt * this.ih;
    for (let j = j0; j <= j1; j++) {
      const hi = rowHi[j];
      for (let i = rowLo[j]; i <= hi; i++) {
        const c = i + j * nx, k = i + j * nxu;
        eddy[c] = kv0;
        if (!(cs2 > 0) || type[c] !== FLUID || visc[c] > 0 || !(mu[k] > 0 && mu[k + 1] > 0 && mv[c] > 0 && mv[c + nx] > 0)) continue;
        const uc = 0.5 * (tu[k] + tu[k + 1]), vc = 0.5 * (tv[c] + tv[c + nx]);
        const s11 = tu[k + 1] - tu[k], s22 = tv[c + nx] - tv[c], s33 = uc / rv[i];
        const uU = mu[k + nxu] > 0 && mu[k + nxu + 1] > 0 ? 0.5 * (tu[k + nxu] + tu[k + nxu + 1]) : uc;
        const uD = mu[k - nxu] > 0 && mu[k - nxu + 1] > 0 ? 0.5 * (tu[k - nxu] + tu[k - nxu + 1]) : uc;
        const vR = mv[c + 1] > 0 && mv[c + 1 + nx] > 0 ? 0.5 * (tv[c + 1] + tv[c + 1 + nx]) : vc;
        const vL = i > PAD && mv[c - 1] > 0 && mv[c - 1 + nx] > 0 ? 0.5 * (tv[c - 1] + tv[c - 1 + nx]) : vc;
        const s12 = 0.25 * (uU - uD + vR - vL);
        const e = kv0 + cs2 * Math.sqrt(2 * (s11 * s11 + s22 * s22 + s33 * s33) + 4 * s12 * s12);
        eddy[c] = e < 0.2 ? e : 0.2;
      }
    }
    for (let j = j0; j <= j1; j++) {
      const hi = rowHi[j];
      for (let i = rowLo[j]; i <= hi; i++) {
        let k = i + j * nxu;
        const r = ru[i];
        if (mu[k] > 0 && r > 0) {
          const c = tu[k], kv = 0.5 * (eddy[i - 1 + j * nx] + eddy[i + j * nx]);
          let l = 0;
          if (mu[k - 1] > 0) l += (tu[k - 1] - c) * (r - 0.5) / r;
          if (mu[k + 1] > 0) l += (tu[k + 1] - c) * (r + 0.5) / r;
          if (mu[k - nxu] > 0) l += tu[k - nxu] - c;
          if (mu[k + nxu] > 0) l += tu[k + nxu] - c;
          u[k] = (c + kv * l) / (1 + kv / (r * r));
        }
        k = i + j * nx;
        if (mv[k] > 0) {
          const c = tv[k], rc = rv[i], kv = 0.5 * (eddy[k - nx] + eddy[k]);
          let l = 0;
          if (mv[k - 1] > 0) l += (tv[k - 1] - c) * (rc - 0.5) / rc;
          if (mv[k + 1] > 0) l += (tv[k + 1] - c) * (rc + 0.5) / rc;
          if (mv[k - nx] > 0) l += tv[k - nx] - c;
          if (mv[k + nx] > 0) l += tv[k + nx] - c;
          v[k] = c + kv * l;
        }
      }
    }
  }

  /**
   * Pressure projection with implicit Darcy drag.
   *
   * Each face ends the step at  u = β (u* - Δp'),  β = 1 / (1 + (ν/K) dt),
   * with p' = p dt / (ρ h). A face stands for a band (or a washer) around the
   * axis, so its area carries its radius r_f as well as its open fraction w_f.
   * Requiring zero net flux out of every liquid cell gives the SPD system
   *     Σ_f r_f w_f β_f (p'_c - p'_nb) = -Σ_f ± r_f w_f β_f u*_f.
   * The face on the axis has r_f = 0, which is the symmetry condition.
   */
  project(dt: number) {
    const { nx, h, type, u, v, wu, wv, cu, cv, tu, tv, ru, rv, fillNorm, visc, slow, p, dens, rowLo, rowHi, cidx } = this;
    const alpha = this.bedAlpha;
    const { d, ax, ay, r, z, s, q, x, pre, pl, pd, pr, pu, axl, ayd, iw, iL, iR, iD, iU } = this.sv;
    const nxu = nx + 1;
    const list = this.fluidList;
    const j0 = this.j0, j1 = this.j1;

    // tu, tv hold β for the velocity update; cu, cv the matrix weights r w β.
    for (let j = j0; j <= j1 + 1; j++) {
      const hi = rowHi[j] + 1;
      for (let i = rowLo[j]; i <= hi; i++) {
        const ku = i + j * nxu, kv = i + j * nx;
        // Drag is ν/K, scaled by the state of the bed on either side of the face. Water
        // moves freely from full pores into emptier ones, but only slowly between two part-full cells.
        const su = slow[kv - 1] < slow[kv] ? slow[kv - 1] : slow[kv], sv = slow[kv - nx] < slow[kv] ? slow[kv - nx] : slow[kv];
        const bu = 1 / (1 + alpha * 0.5 * (visc[kv - 1] + visc[kv]) * su * dt);
        const bv = 1 / (1 + alpha * 0.5 * (visc[kv - nx] + visc[kv]) * sv * dt);
        tu[ku] = bu; tv[kv] = bv;
        cu[ku] = wu[ku] * ru[i] * bu;
        cv[kv] = wv[kv] * rv[i] * bv;
      }
    }

    // Number the liquid cells.
    for (let n = 0; n < this.nFluid; n++) cidx[list[n]] = -1;
    let nf = 0;
    for (let j = j0; j <= j1; j++) {
      const hi = rowHi[j];
      for (let i = rowLo[j]; i <= hi; i++) {
        const c = i + j * nx;
        if (type[c] === FLUID) { cidx[c] = nf; list[nf++] = c; }
      }
    }
    this.nFluid = nf;
    this.pcgIters = 0;

    // Assemble. Pressures from the last step are the starting guess; they scale with dt.
    const rescale = dt / this.lastDt;
    const hOverDt = h / dt;
    const { driftStart, driftK, sparseStart, sparseK, cut, axisFill } = this;
    // Surface tension: at the free surface the liquid is at σκ above the air.
    // That is set as the pressure of the air cell just outside, one value per
    // cell, averaged over itself and its liquid neighbours.
    const { kap, kapOk, pjump, airList, bedCell, wet, capSelf, capList, pStamp } = this;
    const stamp = this.steps + 2;
    for (let a = 0; a < this.nAir; a++) { const c = airList[a]; pjump[c] = 0; p[c] = 0; }
    for (let a = 0; a < this.nCap; a++) capSelf[capList[a]] = 0;
    let nAir = 0, nCap = 0;
    const st = this.sigma > 0 ? this.sigma * dt / (this.rho * h) : 0;
    const capE = this.nBed > 0 ? this.capEntry * dt / (this.rho * h) : 0;
    const capD = Math.min(this.capDry, this.capEntry) * dt / (this.rho * h);
    if (st > 0) {
      for (let n = 0; n < nf; n++) {
        const c = list[n];
        for (let t = 0; t < 4; t++) {
          const a = t === 0 ? c - 1 : t === 1 ? c + 1 : t === 2 ? c - nx : c + nx;
          if (type[a] !== AIR || pjump[a] !== 0 || a - ((a / nx) | 0) * nx < PAD) continue;
          let sum = 0, cntK = 0;
          if (kapOk[a]) { sum += kap[a]; cntK++; }
          if (type[a - 1] === FLUID && kapOk[a - 1]) { sum += kap[a - 1]; cntK++; }
          if (type[a + 1] === FLUID && kapOk[a + 1]) { sum += kap[a + 1]; cntK++; }
          if (type[a - nx] === FLUID && kapOk[a - nx]) { sum += kap[a - nx]; cntK++; }
          if (type[a + nx] === FLUID && kapOk[a + nx]) { sum += kap[a + nx]; cntK++; }
          if (!cntK || sum === 0) continue;
          pjump[a] = st * sum / cntK;
          airList[nAir++] = a;
        }
      }
    }
    // Where the surface is in the coffee bed, the menisci between the grounds
    // take over and the air side is below atmospheric instead (capillary suction):
    //  - in wetted grounds the menisci are pinned and bend as far as they need to:
    //    they carry whatever pressure the water behind them has, between none and
    //    the entry pressure. A bed whose weight of water asks for less than that
    //    stays full and at rest; ask for more and air breaks in; push from behind
    //    and the water comes out. The pressure a meniscus has to carry is read
    //    from the last step, a cell's height up or down for a level face;
    //  - dry grounds pull water in, but weakly, because coffee is slow to wet.
    //    The front then advances as Lucas–Washburn has it, x² = 2 K p t / (μ φ).
    // The suction belongs to the face between a liquid cell and an air cell, so
    // free water that shares the same air cell does not feel it.
    const gh = this.g * dt; // hydrostatic step over one cell, in the solver's pressure units
    if (capE > 0) {
      const was = stamp - 1;
      for (let n = 0; n < nf; n++) {
        const c = list[n];
        if (!bedCell[c]) continue;
        if (type[c - 1] !== AIR && type[c + 1] !== AIR && type[c - nx] !== AIR && type[c + nx] !== AIR) continue;
        // A cell that has only just filled borrows the pressure next to it.
        capSelf[c] = pStamp[c] === was ? p[c] * rescale
          : pStamp[c - nx] === was ? p[c - nx] * rescale - gh
            : pStamp[c + nx] === was ? p[c + nx] * rescale + gh
              : pStamp[c - 1] === was ? p[c - 1] * rescale
                : pStamp[c + 1] === was ? p[c + 1] * rescale : 0;
        capList[nCap++] = c;
      }
    }
    this.nCap = nCap;
    /** Pressure on the air side of the face between liquid cell l and its non-liquid neighbour a. */
    const ghost = capE > 0
      ? (l: number, a: number): number => {
        let g = 0;
        if (bedCell[l]) {
          const dz = a - l;
          g = capSelf[l] - (dz === nx ? gh : dz === -nx ? -gh : 0);
          if (g > 0) g = 0; else if (g < -capE) g = -capE;
        }
        if (bedCell[a]) {
          // Dry grounds on the air side set the pull themselves; wetted ones leave it to the meniscus.
          const w = wet[a];
          return -capD * (1 - w) + g * w;
        }
        return bedCell[l] ? g : pjump[a];
      }
      : (l: number, a: number): number => pjump[a];
    const anyGhost = nAir > 0 || capE > 0;
    this.nAir = nAir;
    let bmax = 0;
    for (let n = 0; n < nf; n++) {
      const c = list[n];
      const row = (c / nx) | 0, i = c - row * nx;
      const ku = c + row; // u-face index of the cell's left face
      const cl = cu[ku], cr = cu[ku + 1], cb = cv[c], ct = cv[c + nx];
      const diag = cl + cr + cb + ct;
      d[n] = diag;
      const nl = cidx[c - 1], nr = cidx[c + 1], nd = cidx[c - nx], nu = cidx[c + nx];
      iL[n] = nl < 0 ? nf : nl; iR[n] = nr < 0 ? nf : nr;
      iD[n] = nd < 0 ? nf : nd; iU[n] = nu < 0 ? nf : nu;
      ax[n] = nr < 0 ? 0 : -cr; ay[n] = nu < 0 ? 0 : -ct;
      axl[n] = nl < 0 ? 0 : -cl; ayd[n] = nd < 0 ? 0 : -cb;
      let b = -(cr * u[ku + 1] - cl * u[ku] + ct * v[c + nx] - cb * v[c]);
      if (anyGhost) {
        if (nl < 0) b += cl * ghost(c, c - 1);
        if (nr < 0) b += cr * ghost(c, c + 1);
        if (nd < 0) b += cb * ghost(c, c - nx);
        if (nu < 0) b += ct * ghost(c, c + nx);
      }
      // Keep the particle density honest so pools hold the volume that was poured:
      // crowded cells push outwards, and under-filled cells well below the
      // surface (sparse drips pile up like snow otherwise) close up.
      const ratio = dens[c] * fillNorm[i];
      if (ratio > driftStart) {
        b += driftK * Math.min(ratio - driftStart, 0.5) * hOverDt * diag * 0.25;
      } else if (ratio < sparseStart && !cut[c] && type[c - nx] !== AIR) {
        let sink = 0;
        if ((i === PAD ? nr : nl) >= 0 && nr >= 0 && nu >= 0 && type[c + 2 * nx] === FLUID) sink = sparseK * hOverDt;
        // A stream thinner than a cell that runs into a pool down the axis: the pool closes
        // round it within a cell or so of travel, where the solver would see a full cell go by.
        if (i === PAD && axisFill > 0 && nr >= 0 && type[c + 1 + nx] === FLUID && !(visc[c] > 0)) {
          const through = Math.min(axisFill * 0.5 * Math.abs(v[c] + v[c + nx]), 0.5 * hOverDt);
          if (through > sink) sink = through;
        }
        b -= sink * Math.min(sparseStart - ratio, 0.5) * diag * 0.25;
      }
      r[n] = b;
      // Errors are judged per unit of face area, so the small cells by the axis count as much as the big outer ones.
      const wgt = 1 / rv[i];
      iw[n] = wgt;
      const ab = (b < 0 ? -b : b) * wgt;
      if (ab > bmax) bmax = ab;
      x[n] = p[c] * rescale;
    }
    d[nf] = ax[nf] = ay[nf] = r[nf] = z[nf] = s[nf] = q[nf] = x[nf] = pre[nf] = 0;

    if (nf > 0 && bmax > 0) {
      // MIC(0) preconditioner (Bridson, "Fluid Simulation for Computer Graphics").
      const tau = 0.97, sigma = 0.25;
      for (let n = 0; n < nf; n++) {
        const l = iL[n], dn = iD[n];
        const al = axl[n] * pre[l], ad = ayd[n] * pre[dn];
        let e = d[n] - al * al - ad * ad - tau * (al * ay[l] * pre[l] + ad * ax[dn] * pre[dn]);
        if (e < sigma * d[n]) e = d[n];
        const pi = 1 / Math.sqrt(e);
        pre[n] = pi;
        pl[n] = al; pd[n] = ad;
        pr[n] = ax[n] * pi; pu[n] = ay[n] * pi;
      }
      const tol = Math.max(this.pcgAbsTol, this.pcgTol * bmax);
      // r = b - A x
      let rmax = 0;
      for (let n = 0; n < nf; n++) {
        const a = d[n] * x[n] + ax[n] * x[iR[n]] + axl[n] * x[iL[n]] + ay[n] * x[iU[n]] + ayd[n] * x[iD[n]];
        const res = r[n] - a;
        q[n] = res;
        const m = (res < 0 ? -res : res) * iw[n];
        if (m > rmax) rmax = m;
      }
      for (let n = 0; n < nf; n++) r[n] = q[n];
      if (rmax > tol) {
        let sigmaN = this._precondition(nf);
        for (let n = 0; n < nf; n++) s[n] = z[n];
        let it = 0;
        for (; it < this.pcgMaxIter; it++) {
          let sAs = 0;
          for (let n = 0; n < nf; n++) {
            const sn = s[n];
            const a = d[n] * sn + ax[n] * s[iR[n]] + axl[n] * s[iL[n]] + ay[n] * s[iU[n]] + ayd[n] * s[iD[n]];
            z[n] = a;
            sAs += a * sn;
          }
          if (!(sAs > 0)) break;
          const alpha = sigmaN / sAs;
          rmax = 0;
          for (let n = 0; n < nf; n++) {
            x[n] += alpha * s[n];
            const res = r[n] - alpha * z[n];
            r[n] = res;
            const m = (res < 0 ? -res : res) * iw[n];
            if (m > rmax) rmax = m;
          }
          z[nf] = 0;
          if (rmax <= tol) { it++; break; }
          const sigmaNew = this._precondition(nf);
          const beta = sigmaNew / sigmaN;
          for (let n = 0; n < nf; n++) s[n] = z[n] + beta * s[n];
          sigmaN = sigmaNew;
        }
        this.pcgIters = it;
      }
    }
    for (let n = 0; n < nf; n++) { const c = list[n]; p[c] = x[n]; pStamp[c] = stamp; }
    for (let a = 0; a < nAir; a++) { const c = airList[a]; p[c] = pjump[c]; }

    // Velocity update; faces closed by solids are refilled by extrapolation.
    const { mu, mv, validU, validV } = this;
    validU.fill(0); validV.fill(0);
    for (let j = j0; j <= j1; j++) {
      const hi = rowHi[j];
      for (let i = rowLo[j]; i <= hi; i++) {
        const c = i + j * nx;
        let k = i + j * nxu;
        const wetC = type[c] === FLUID;
        if (wu[k] > 0) {
          const beta = tu[k], wetL = type[c - 1] === FLUID;
          if (wetC || wetL) {
            const hi = wetC ? p[c] : ghost(c - 1, c), lo = wetL ? p[c - 1] : ghost(c, c - 1);
            u[k] = beta * (u[k] - (hi - lo)); validU[k] = 1;
          } else if (mu[k] > 0) { u[k] *= beta; validU[k] = 1; }
        }
        k = c;
        if (wv[k] > 0) {
          const beta = tv[k], wetD = type[k - nx] === FLUID;
          if (wetC || wetD) {
            const hi = wetC ? p[k] : ghost(k - nx, k), lo = wetD ? p[k - nx] : ghost(k, k - nx);
            v[k] = beta * (v[k] - (hi - lo)); validV[k] = 1;
          } else if (mv[k] > 0) { v[k] *= beta; validV[k] = 1; }
        }
      }
    }
  }

  /** z = M⁻¹ r for the MIC(0) factor; returns z·r. */
  _precondition(nf: number): number {
    const { r, z, q, pre, pl, pd, pr, pu, iL, iR, iD, iU } = this.sv;
    q[nf] = 0; z[nf] = 0;
    for (let n = 0; n < nf; n++) q[n] = (r[n] - pl[n] * q[iL[n]] - pd[n] * q[iD[n]]) * pre[n];
    let dot = 0;
    for (let n = nf - 1; n >= 0; n--) {
      const t = (q[n] - pr[n] * z[iR[n]] - pu[n] * z[iU[n]]) * pre[n];
      z[n] = t;
      dot += t * r[n];
    }
    return dot;
  }

  /** Carry face velocities a few cells past the liquid so particles near the surface can sample them. */
  extrapolate(a: Float64Array, valid: Uint8Array, w: number, layers: number): void {
    const { rowLo, rowHi, j0, j1 } = this;
    for (let L = 1; L <= layers; L++) {
      for (let j = j0; j <= j1; j++) {
        const hi = rowHi[j];
        for (let i = rowLo[j]; i <= hi; i++) {
          const k = i + j * w;
          if (valid[k]) continue;
          let sum = 0, n = 0, m;
          m = valid[k - 1]; if (m && m <= L) { sum += a[k - 1]; n++; }
          m = valid[k + 1]; if (m && m <= L) { sum += a[k + 1]; n++; }
          m = valid[k - w]; if (m && m <= L) { sum += a[k - w]; n++; }
          m = valid[k + w]; if (m && m <= L) { sum += a[k + w]; n++; }
          if (n) { a[k] = sum / n; valid[k] = L + 1; }
        }
      }
    }
    for (let j = j0; j <= j1; j++) {
      const hi = rowHi[j];
      for (let i = rowLo[j]; i <= hi; i++) { const k = i + j * w; if (!valid[k]) a[k] = 0; }
    }
  }

  /** APIC transfer back: velocity and its gradient at each particle. */
  gridToParticles() {
    const { nx, ih, n, px, py, pvx, pvy, c11, c12, c21, c22, u, v, ipor } = this;
    const nxu = nx + 1;
    let vmax2 = 0;
    for (let p = 0; p < n; p++) {
      const gx = px[p] * ih, gy = py[p] * ih;
      let vx, vy;
      {
        const fy = gy - 0.5;
        const i0 = gx | 0, j0 = fy | 0, tx = gx - i0, ty = fy - j0, k = i0 + j0 * nxu;
        const a = u[k], b = u[k + 1], c = u[k + nxu], d = u[k + nxu + 1];
        vx = (1 - tx) * (1 - ty) * a + tx * (1 - ty) * b + (1 - tx) * ty * c + tx * ty * d;
        c11[p] = ((b - a) * (1 - ty) + (d - c) * ty) * ih;
        c12[p] = ((c - a) * (1 - tx) + (d - b) * tx) * ih;
      }
      {
        const fx = gx - 0.5;
        const i0 = fx | 0, j0 = gy | 0, tx = fx - i0, ty = gy - j0, k = i0 + j0 * nx;
        const a = v[k], b = v[k + 1], c = v[k + nx], d = v[k + nx + 1];
        vy = (1 - tx) * (1 - ty) * a + tx * (1 - ty) * b + (1 - tx) * ty * c + tx * ty * d;
        c21[p] = ((b - a) * (1 - ty) + (d - c) * ty) * ih;
        c22[p] = ((c - a) * (1 - tx) + (d - b) * tx) * ih;
      }
      pvx[p] = vx; pvy[p] = vy;
      // The grid carries the flow per unit of total area; between the grounds the water itself is faster.
      const ip = ipor[(gx | 0) + (gy | 0) * nx];
      const s2 = (vx * vx + vy * vy) * ip * ip;
      if (s2 > vmax2) vmax2 = s2;
    }
    this.vmax = Math.sqrt(vmax2);
  }

  /**
   * Push a particle out of solids along the distance gradient; kill inward
   * velocity. The grid's distance samples only decide whether a particle is
   * close to a wall; the push itself uses the exact distance, which still
   * points the right way deep inside a wall that is only a couple of cells thick.
   */
  collide(p: number) {
    const { nx, ih, phi, px, py, pvx, pvy, scene } = this;
    const nxn = nx + 1;
    if (px[p] < this.xoff) { px[p] = 2 * this.xoff - px[p]; if (pvx[p] < 0) pvx[p] = -pvx[p]; }
    const gx = px[p] * ih, gy = py[p] * ih;
    const i = gx | 0, j = gy | 0, tx = gx - i, ty = gy - j, k = i + j * nxn;
    const a = phi[k], b = phi[k + 1], c = phi[k + nxn], d = phi[k + nxn + 1];
    if ((1 - tx) * (1 - ty) * a + tx * (1 - ty) * b + (1 - tx) * ty * c + tx * ty * d >= this.rc) return;
    const x = this.x0 + px[p] - this.xoff, y = py[p];
    const f = scene.sdf(x, y);
    if (f >= this.rc) return;
    const e = 0.25 * this.h;
    let gxn = scene.sdf(x + e, y) - scene.sdf(Math.abs(x - e - this.x0) + this.x0, y);
    let gyn = scene.sdf(x, y + e) - scene.sdf(x, y - e);
    const len = Math.sqrt(gxn * gxn + gyn * gyn);
    if (len < 1e-12) return;
    gxn /= len; gyn /= len;
    const push = this.rc - f;
    px[p] += gxn * push; py[p] += gyn * push;
    if (px[p] < this.xoff) px[p] = 2 * this.xoff - px[p];
    const vn = pvx[p] * gxn + pvy[p] * gyn;
    if (vn < 0) { pvx[p] -= vn * gxn; pvy[p] -= vn * gyn; }
  }

  /** Move particles, keep them out of solids, and run the brewing chemistry and the traffic in grounds. */
  advect(dt: number) {
    const { nx, h, ih, px, py, pvx, pvy, pc, pm, pT, pe, bedCell, sol, wet, xoff, g } = this;
    const { type, cut, bedT, bedMass, bodies, scene, cw, cCoffee, ambient } = this;
    const { pf, pg, pga, pgs, por, ipor, fines, soaked, gMax, theta, tip, cnt, bufG, bufA, bufS, bufH, bufM, bufList, bub } = this;
    // A layer one cell thick against a wall or the air trades heat at h_coefficient / (ρ c h) per second.
    const fWall = this.hWall / (this.rho * cw * h) * dt, fAir = this.hAir / (this.rho * cw * h) * dt;
    const fBed = 1 - Math.exp(-dt / this.tauBed);
    const arrK = this.extractEa / 8.314, arrRef = 1 / (this.refTemp + 273.15);
    const lo = 1.5 * h, hiX = this.nx * h - 1.5 * h, hiY = this.ny * h - 1.5 * h;
    const maxMove = 0.6 * h;
    const fAbs = 1 - Math.exp(-dt / this.absorbTau);
    const fAbsClump = 1 - Math.exp(-dt / (this.absorbTau * (1 + this.clumpSlow))), clump = this.clump;
    const kEx = this.kEx * this.grind * dt, kSurf = this.kSurf * dt, cSat = this.cSat;
    const ar = this.absorbRatio, yieldMax = this.maxYield;
    // Fines: a cell's loose fines per unit of water in its pores, picked up along the way.
    const kPick = this.finesPickup * dt, iSpeed = 1 / this.finesSpeed, kPore = this.bulkDensity / this.rho, bedFloor = this.bedFloor;
    // Grounds: water faster than vCrit lifts them off the bed's surface, in proportion to
    // how much faster it is; what is being carried sinks one cell in h / (settling speed).
    const vCrit = this.erodeSpeed, kErode = this.erosion * kPore * dt * ih;
    // Bubbles leaving the bed rise through the water at bubbleRise and stir up the grounds in
    // their wakes. The share of the water they stir goes with the gas flux out of the cell below.
    const vent = this.vent, vBub = this.bubbleRise, kVent = this.ventStir * this.bulkDensity * h / (this.ventTau * this.bubbleRise);
    const kBub = vBub > vCrit ? kErode * (vBub - vCrit) : 0;
    // In the spoon's reach the water moves at least as fast as the spoon, as far as lifting the grounds is concerned.
    const stirring = this.stirLeft > 0, vS = this.stirSpeed, sFloor = this.stirFloor, knock = this.knock;
    const fSettle = Math.min(1, this.groundsSettle * (g / 9.81) * dt * ih), pack = 0.9;
    let nBuf = 0;
    for (let p = this.n - 1; p >= 0; p--) {
      // In the bed the water only has the pores to move through, so it travels 1/φ times as fast as the flux.
      const ip = ipor[((px[p] * ih) | 0) + ((py[p] * ih) | 0) * nx];
      const vx = pvx[p], vy = pvy[p];
      const speed = Math.sqrt(vx * vx + vy * vy) * ip;
      const dist = speed * dt;
      if (dist > maxMove) {
        // Fast movers (the kettle stream) check for walls along the way.
        const ns = Math.min(8, Math.ceil(dist / maxMove));
        const sdt = dt / ns * ip;
        for (let k = 0; k < ns; k++) {
          px[p] += pvx[p] * sdt; py[p] += pvy[p] * sdt;
          if (!(px[p] < hiX && py[p] > lo && py[p] < hiY)) break;
          this.collide(p);
        }
      } else {
        px[p] += vx * ip * dt; py[p] += vy * ip * dt;
      }
      // Crossing the axis is the same as coming back out on this side.
      if (px[p] < xoff) { px[p] = 2 * xoff - px[p]; pvx[p] = -pvx[p]; }
      let sp = speed, stirred = false;
      if (stirring) {
        const f = sFloor[(px[p] * ih) | 0];
        if (f >= 0 && ((py[p] * ih) | 0) >= f) { stirred = true; if (sp < vS) sp = vS; }
      }
      const x = px[p], y = py[p];
      if (!(x < hiX && y > lo && y < hiY)) {
        this.soluteLost += pc[p] * pm[p] + pgs[p]; // with the solubles still in the grounds it carries
        this.finesLost += pf[p] * pm[p];
        this.groundsLost += pg[p];
        this.lostMass += pm[p];
        this.heatLost += (pm[p] * cw + pg[p] * cCoffee + pga[p] * cw) * pT[p];
        this.removeParticle(p);
        continue;
      }
      // A falling stream keeps its energy; once it has lost a quarter of it, it has landed.
      if (pe[p] > 0 && 0.5 * (vx * vx + vy * vy) < 0.75 * (pe[p] - g * y)) pe[p] = 0;
      const ci = (x * ih) | 0, c = ci + ((y * ih) | 0) * nx;
      // Water that has left the bottom of the bed has gone through the paper; the fines
      // it carried stay behind, and so does anything bigger.
      if (y < bedFloor && !bedCell[c]) {
        if (pf[p] > 0) { this.finesAtPaper += pf[p] * pm[p]; pf[p] = 0; }
        if (pg[p] > 0) {
          // ...on the nearest part of the paper, if the water left to one side of it.
          let k = ci + this.jLow * nx;
          while (k > PAD + this.jLow * nx && !(gMax[k] > 0)) k--;
          this._deposit(k, pg[p], pga[p], pgs[p], pT[p]); pg[p] = 0; pga[p] = 0; pgs[p] = 0;
        }
      }
      // What this particle takes to warm up: its water, and any grounds it carries with the water in them.
      let cp = pm[p] * cw + pg[p] * cCoffee + pga[p] * cw;
      // Heat given to whatever wall this water touches, and to the air above it.
      if (cut[c]) {
        const b = bodies[scene.region ? Math.min(1, scene.region(this.x0 + x - xoff, y)) : 0];
        const dT = fWall * (pT[p] - b.T);
        pT[p] -= dT; b.T += dT * cp / b.C;
      }
      const open = +(type[c - 1] === AIR) + +(type[c + 1] === AIR) + +(type[c - nx] === AIR) + +(type[c + nx] === AIR);
      if (open) {
        const dT = Math.min(0.5, fAir * open) * (pT[p] - ambient);
        pT[p] -= dT; this.heatToAir += dT * cp;
      }
      // Cooler water extracts more slowly (Arrhenius).
      const G = bedMass[c];
      const kT = (G > 0 || pg[p] > 0) && pc[p] < cSat ? kEx * Math.exp(arrK * (arrRef - 1 / (pT[p] + 273.15))) : 0;
      if (G > 0) {
        if (bedCell[c]) pe[p] = 0;
        const cap = ar * G - soaked[c];
        if (cap > 0) {
          // Dry grounds soak water up; whatever it had dissolved stays with it. Bubbles keep some of it off.
          let dm = pm[p] * (clump[c] ? fAbsClump : fAbs) * (1 - bub[c]);
          if (!clump[c] && pm[p] - dm < 0.1 * this.targetMass(x - xoff)) dm = pm[p];
          if (dm > cap) dm = cap;
          sol[c] += pc[p] * dm;
          fines[c] += pf[p] * dm;
          this.absorbedMass += dm;
          // The water soaked up brings its heat into the grounds.
          const cb = G * cCoffee + soaked[c] * cw, ca = dm * cw;
          bedT[c] = (cb * bedT[c] + ca * pT[p]) / (cb + ca);
          soaked[c] += dm;
          pm[p] -= dm; cp -= ca;
          if (!(pm[p] > 0)) {
            if (pg[p] > 0) this._deposit(c, pg[p], pga[p], pgs[p], pT[p]);
            this.removeParticle(p);
            continue;
          }
        }
        {
          // Water passing through and the grounds around it settle towards one temperature.
          const cb = G * cCoffee + soaked[c] * cw;
          const q = fBed * (pT[p] - bedT[c]) * cp * cb / (cp + cb);
          pT[p] -= q / cp; bedT[c] += q / cb;
        }
        if (kT > 0) {
          // A cell that is only part grounds has that much less for the water to work on,
          // and grounds wrapped in bubbles are that much less in touch with it.
          const mW = pm[p], th = theta[c];
          let dm = kT * (sol[c] / (yieldMax * G)) * (cSat - pc[p]) * mW * (th < 1 ? th : 1) * (1 - bub[c]) * wet[c];
          if (dm > sol[c]) dm = sol[c];
          sol[c] -= dm; pc[p] += dm / mW;
        }
        const fc = fines[c];
        if (fc > 0) {
          // Flow through the pores carries loose fines off, and fast flow stirs up more.
          let dm = pm[p] * fc / (por[c] * gMax[c]) * kPore * kPick * speed * (1 + speed * iSpeed);
          if (dm > fc) dm = fc;
          fines[c] = fc - dm; pf[p] += dm / pm[p];
        }
        // Grounds at the face of the bed go with fast water. Those inside it are held by their
        // neighbours, and those in the point of the paper are wedged there.
        if (sp > vCrit && kErode > 0 && !tip[c] &&
            (theta[c] < 0.5 || (gMax[c + nx] > 0 && theta[c + nx] < 0.5) ||
             (gMax[c - 1] > 0 && theta[c - 1] < 0.5) || (gMax[c + 1] > 0 && theta[c + 1] < 0.5))) {
          this._erode(p, c, kErode * (sp - vCrit) * pm[p]);
        }
      } else {
        let b = c - nx;
        if (bedMass[b] > 0 && speed > knock[b % nx]) knock[b % nx] = speed;
        if (sp > vCrit && kErode > 0 && bedMass[b] > 0 && !tip[b]) this._erode(p, b, kErode * (sp - vCrit) * pm[p]);
        if (kBub > 0 && vent[b] > 0 && bedMass[b] > 0 && !tip[b]) {
          // Gas flux = vent / ventTau over the cell's top face, gMax / (bulkDensity h).
          const stir = vent[b] * kVent / gMax[b];
          const g0 = bedMass[b];
          this._erode(p, b, kBub * (stir < 1 ? stir : 1) * pm[p]);
          this.groundsByGas += g0 - bedMass[b];
        }
        if (!bedCell[b]) b -= nx;
        if (b >= 0 && bedCell[b] && pc[p] < cSat) {
          // Water stirring just above the bed picks up solubles from its surface.
          const mW = pm[p];
          const agit = stirred ? 1 : Math.min(1, Math.sqrt(vx * vx + vy * vy) * 8);
          let dm = kSurf * agit * wet[b] * (1 - bub[b]) * (sol[b] / (yieldMax * bedMass[b])) * (cSat - pc[p]) * mW;
          if (dm > sol[b]) dm = sol[b];
          sol[b] -= dm; pc[p] += dm / mW;
        }
      }
      // Grounds riding in this water keep soaking and brewing, and sink.
      const L = pg[p];
      if (L > 0) {
        const cap = ar * L - pga[p];
        if (cap > 0) {
          let dm = pm[p] * fAbs;
          if (dm > cap) dm = cap;
          if (dm > 0.5 * pm[p]) dm = 0.5 * pm[p];
          const keep = pm[p] / (pm[p] - dm);
          pgs[p] += pc[p] * dm; pga[p] += dm; pm[p] -= dm; pf[p] *= keep;
          this.absorbedMass += dm;
        }
        if (kT > 0) {
          const mW = pm[p];
          let dm = kT * (pgs[p] / (yieldMax * L)) * (cSat - pc[p]) * mW;
          if (dm > pgs[p]) dm = pgs[p];
          pgs[p] -= dm; pc[p] += dm / mW;
        }
        const calm = sp < vCrit;
        if (theta[c] >= pack) {
          // Water seeping into packed grounds leaves what it carried at the door.
          if (calm) { this._deposit(c, L, pga[p], pgs[p], pT[p]); pg[p] = 0; pga[p] = 0; pgs[p] = 0; }
        } else if (fSettle > 0) {
          const f = L < 1e-6 * pm[p] ? 1 : fSettle;
          const dg = L * f, da = pga[p] * f, ds = pgs[p] * f, d = c - nx;
          if (!(gMax[d] > 0) || theta[d] >= pack) {
            // Nothing to sink into below: they come to rest here, unless the water is still fast enough to keep them up.
            if (!calm) continue;
            this._deposit(c, dg, da, ds, pT[p]);
          } else if (cnt[d] === 0) {
            // No water below. Onto loose grounds they settle; over air they stay with the drop.
            if (!calm || !(bedMass[d] > 0)) continue;
            this._deposit(d, dg, da, ds, pT[p]);
          } else {
            if (bufG[d] === 0) bufList[nBuf++] = d;
            bufG[d] += dg; bufA[d] += da; bufS[d] += ds; bufH[d] += (dg * cCoffee + da * cw) * pT[p];
          }
          if (f === 1) { pg[p] = 0; pga[p] = 0; pgs[p] = 0; } else { pg[p] = L - dg; pga[p] -= da; pgs[p] -= ds; }
        }
      }
    }
    if (nBuf) {
      // Hand what sank out of each cell to the water now in the cell below, by mass.
      const n = this.n;
      for (let p = 0; p < n; p++) {
        const c = ((px[p] * ih) | 0) + ((py[p] * ih) | 0) * nx;
        if (bufG[c] > 0) bufM[c] += pm[p];
      }
      for (let p = 0; p < n; p++) {
        const c = ((px[p] * ih) | 0) + ((py[p] * ih) | 0) * nx;
        if (!(bufG[c] > 0)) continue;
        const sh = pm[p] / bufM[c], dg = sh * bufG[c], da = sh * bufA[c];
        const cp = pm[p] * cw + pg[p] * cCoffee + pga[p] * cw, ca = dg * cCoffee + da * cw;
        pT[p] = (cp * pT[p] + sh * bufH[c]) / (cp + ca);
        pg[p] += dg; pga[p] += da; pgs[p] += sh * bufS[c];
      }
      for (let k = 0; k < nBuf; k++) {
        const c = bufList[k];
        // No water there after all: they stay in the cell they were sinking out of.
        if (!(bufM[c] > 0)) this._deposit(c + nx, bufG[c], bufA[c], bufS[c], bufH[c] / (bufG[c] * cCoffee + bufA[c] * cw));
        bufG[c] = 0; bufA[c] = 0; bufS[c] = 0; bufH[c] = 0; bufM[c] = 0;
      }
    }
  }

  /**
   * Keep the particles evenly spread. They are first reordered by cell, which
   * makes the neighbour search (and every other particle loop) walk memory in
   * order. Then:
   *  - rings that have drifted inwards stand for more room than a particle
   *    should, so they are split; where too many small ones crowd a cell, the
   *    lightest are merged. Mass, momentum and solute are conserved by both;
   *  - overlapping pairs are relaxed apart, each keeping a spacing that matches
   *    the room its ring takes up in the cross-section.
   */
  separate() {
    const { nx, ny, ih, h, cellStart, sorted, pcell, xoff, rho } = this;
    const n = this.n;
    const N = nx * ny;
    // Start from particles that are clear of the walls, so pushing them apart cannot bury one.
    for (let p = 0; p < n; p++) this.collide(p);
    {
      const { px, py } = this;
      cellStart.fill(0);
      for (let p = 0; p < n; p++) {
        const c = ((px[p] * ih) | 0) + ((py[p] * ih) | 0) * nx;
        pcell[p] = c;
        cellStart[c]++;
      }
      let acc = 0;
      for (let c = 0; c < N; c++) { acc += cellStart[c]; cellStart[c] = acc; }
      cellStart[N] = acc;
      for (let p = 0; p < n; p++) sorted[--cellStart[pcell[p]]] = p;
      const B = this._back || (this._back = {});
      const arrays: Record<ParticleKey, Float32Array | Float64Array> = this;
      for (const key of ['px', 'py', 'pvx', 'pvy', 'c11', 'c12', 'c21', 'c22', 'pc', 'pf', 'pg', 'pga', 'pgs', 'pe', 'pjx', 'pm', 'pT'] as const) {
        const src = arrays[key];
        const dst = B[key] || (B[key] = src instanceof Float64Array ? new Float64Array(src.length) : new Float32Array(src.length));
        for (let a = 0; a < n; a++) dst[a] = src[sorted[a]];
        arrays[key] = dst; B[key] = src;
      }
      const cdst = B.pcell || (B.pcell = new Int32Array(pcell.length));
      for (let a = 0; a < n; a++) cdst[a] = pcell[sorted[a]];
      this.pcell = cdst; B.pcell = pcell;
    }
    const { px, py, pvx, pvy, c11, c12, c21, c22, pc, pf, pg, pga, pgs, pm, pT, pe, pjx, ps, por, cw, cCoffee } = this;
    const cell = this.pcell;

    // Merge: a cell's lightest particle joins its nearest neighbour while the cell is over-full or it is a crumb.
    const maxPer = this.maxPerCell;
    for (let a = 0; a < n;) {
      const c = cell[a], b = cellStart[c + 1];
      if (b - a > 1) {
        const mT = this.targetMass((c - ((c / nx) | 0) * nx - PAD + 0.5) * h) * por[c];
        let alive = b - a;
        while (alive > 1) {
          let l = -1, ml = Infinity;
          for (let q = a; q < b; q++) { const m = pm[q]; if (m > 0 && m < ml) { ml = m; l = q; } }
          if (!(alive > maxPer || ml < 0.25 * mT)) break;
          let k = -1, best = Infinity;
          for (let q = a; q < b; q++) {
            if (q === l || !(pm[q] > 0) || ml + pm[q] > 1.3 * mT) continue;
            const dx = px[q] - px[l], dy = py[q] - py[l], d2 = dx * dx + dy * dy;
            if (d2 < best) { best = d2; k = q; }
          }
          if (k < 0) break;
          const mk = pm[k], m = mk + ml, wk = mk / m, wl = ml / m;
          px[k] = wk * px[k] + wl * px[l]; py[k] = wk * py[k] + wl * py[l];
          pvx[k] = wk * pvx[k] + wl * pvx[l]; pvy[k] = wk * pvy[k] + wl * pvy[l];
          c11[k] = wk * c11[k] + wl * c11[l]; c12[k] = wk * c12[k] + wl * c12[l];
          c21[k] = wk * c21[k] + wl * c21[l]; c22[k] = wk * c22[k] + wl * c22[l];
          pc[k] = wk * pc[k] + wl * pc[l];
          pf[k] = wk * pf[k] + wl * pf[l];
          if (pg[k] > 0 || pg[l] > 0) {
            // Grounds being carried add to what each particle takes to warm up.
            const ck = mk * cw + pg[k] * cCoffee + pga[k] * cw, cl = ml * cw + pg[l] * cCoffee + pga[l] * cw;
            pT[k] = (ck * pT[k] + cl * pT[l]) / (ck + cl);
            pg[k] += pg[l]; pga[k] += pga[l]; pgs[k] += pgs[l];
            pg[l] = 0; pga[l] = 0; pgs[l] = 0;
          } else pT[k] = wk * pT[k] + wl * pT[l];
          if (!(pe[l] > 0)) pe[k] = 0;
          pm[k] = m;
          pm[l] = 0; px[l] = NaN; // dropped once the pass is over
          alive--;
        }
      }
      a = b;
    }

    // Split, and work out the spacing each particle keeps.
    const spacing = this.dMin / h, sMax = 0.75 * h;
    const rand = this.rand;
    for (let p = 0; p < n; p++) {
      let m = pm[p];
      if (!(m > 0)) { ps[p] = 0; continue; }
      const r = px[p] - xoff, re = r > 0.5 * h ? r : 0.5 * h;
      // In the bed a particle stands for the water in the pores, so there it is lighter for the room it takes.
      const open = por[cell[p]];
      const mT = rho * TWO_PI * re * h * h / this.ppc * open;
      if (m > (open < 1 ? 1.5 : 2) * mT && this.n < this.maxP) {
        const half = 0.5 * m;
        const side = Math.min(sMax, Math.sqrt(half / (rho * open * TWO_PI * re)));
        const ang = rand() * TWO_PI, ox = 0.5 * side * Math.cos(ang), oy = 0.5 * side * Math.sin(ang);
        const q = this.addParticle(Math.max(xoff, px[p] + ox), py[p] + oy, pvx[p], pvy[p], pc[p], half);
        c11[q] = c11[p]; c12[q] = c12[p]; c21[q] = c21[p]; c22[q] = c22[p];
        pe[q] = pe[p]; pjx[q] = pjx[p]; pT[q] = pT[p]; pf[q] = pf[p];
        if (pg[p] > 0) { pg[q] = pg[p] *= 0.5; pga[q] = pga[p] *= 0.5; pgs[q] = pgs[p] *= 0.5; }
        px[p] = Math.max(xoff, px[p] - ox); py[p] -= oy;
        pm[p] = m = half;
      }
      const side = Math.sqrt(m / (rho * open * TWO_PI * re));
      ps[p] = (side < sMax ? side : sMax) * spacing;
    }

    const kMix = this.kMix, kMixT = this.kMixT;
    const o1 = 1, o2 = nx - 1, o3 = nx, o4 = nx + 1;
    for (let p = 0; p < n; p++) {
      const mp = pm[p];
      if (!(mp > 0)) continue;
      const c = cell[p], sp = ps[p];
      let x = px[p], y = py[p];
      for (let t = 0; t < 5; t++) {
        let m, end;
        // In the particle's own cell, start just after it so each pair is met once.
        if (t === 0) { m = p + 1; end = cellStart[c + 1]; }
        else { const cc = c + (t === 1 ? o1 : t === 2 ? o2 : t === 3 ? o3 : o4); m = cellStart[cc]; end = cellStart[cc + 1]; }
        for (; m < end; m++) {
          const dx = px[m] - x, dy = py[m] - y;
          const d2 = dx * dx + dy * dy;
          const dm = sp + ps[m];
          if (!(d2 < dm * dm) || d2 === 0) continue; // also skips merged-away particles (NaN)
          const d = Math.sqrt(d2);
          const mm = pm[m], inv = 1 / (mp + mm);
          const sft = (dm - d) / d;
          // The lighter ring moves further, so the pair's centre of mass stays put.
          const fp = sft * mm * inv, fm = sft * mp * inv;
          x -= dx * fp; y -= dy * fp;
          px[m] += dx * fm; py[m] += dy * fm;
          const flux = 2 * kMix * mp * mm * inv * (pc[m] - pc[p]);
          pc[p] += flux / mp; pc[m] -= flux / mm;
          const dust = 2 * kMix * mp * mm * inv * (pf[m] - pf[p]);
          pf[p] += dust / mp; pf[m] -= dust / mm;
          const heat = 2 * kMixT * mp * mm * inv * (pT[m] - pT[p]);
          if (pg[p] > 0 || pg[m] > 0) {
            const q = heat * cw;
            pT[p] += q / (mp * cw + pg[p] * cCoffee + pga[p] * cw); pT[m] -= q / (mm * cw + pg[m] * cCoffee + pga[m] * cw);
          } else { pT[p] += heat / mp; pT[m] -= heat / mm; }
        }
      }
      px[p] = x; py[p] = y;
    }
    for (let p = n - 1; p >= 0; p--) if (!(pm[p] > 0)) this.removeParticle(p);
    for (let p = 0; p < this.n; p++) this.collide(p);
  }

  /** Pressure in pascals at a cell (the solve itself works in velocity units). */
  pressurePa(c: number): number { return this.p[c] * this.rho * this.h / this.lastDt; }

  /** Mass balance and brew metrics. Masses in grams. */
  stats() {
    let frothMax = 0;
    for (let a = 0; a < this.froth.length; a++) if (this.froth[a] > frothMax) frothMax = this.froth[a];
    const { n, px, py, pc, pm, scene, x0, xoff } = this;
    const { pT, cw } = this;
    let md = 0, ms = 0, msp = 0, mb = 0, sd = 0, ss = 0, td = 0, ts = 0, heatWater = 0, dust = 0, afloat = 0;
    const { nx, ny, ih, bedCell, pg, pga, cCoffee } = this;
    for (let p = 0; p < n; p++) {
      const r = scene.region ? scene.region(x0 + px[p] - xoff, py[p]) : 0;
      const m = pm[p];
      heatWater += (m * cw + pg[p] * cCoffee + pga[p] * cw) * pT[p];
      dust += m * this.pf[p];
      afloat += pg[p];
      if (bedCell[((px[p] * ih) | 0) + ((py[p] * ih) | 0) * nx]) mb += m;
      if (r === 0) { md += m; sd += pc[p] * m; td += pT[p] * m; } else if (r === 1) { ms += m; ss += pc[p] * m; ts += pT[p] * m; } else msp += m;
    }
    let crackM = 0, dryM = 0, bedC = 0, heatBed = 0, loose = 0, loose0 = 0, resting = 0, gasLeft = 0, bubbles = 0;
    for (let c = this.jLow * nx; c < nx * ny; c++) {
      loose0 += this.fines0[c];
      const G = this.bedMass[c];
      if (!(G > 0)) continue;
      gasLeft += this.gas[c];
      const wetC = this.absorbRatio > 0 ? this.soaked[c] / (this.absorbRatio * G) : 1;
      if (wetC < 1) dryM += G * (1 - wetC);
      crackM += G * this.crack[c];
      bubbles += this.gasV[c];
      const cb = G * cCoffee + this.soaked[c] * cw;
      bedC += cb; heatBed += cb * this.bedT[c];
      loose += this.fines[c]; resting += G;
    }
    let heatBodies = 0, heat0 = this.doseMass * this.cCoffee * this.ambient;
    for (const b of this.bodies) { heatBodies += b.C * b.T; heat0 += b.C * this.ambient; }
    const dose = this.doseMass * 1000;
    return {
      time: this.time,
      particles: n,
      dose,
      poured: this.pouredMass * 1000,
      inDripper: md * 1000,                  // all the liquid in the dripper, the bed's pores included
      inBed: mb * 1000,                      // the part of it in the pores
      inServer: ms * 1000,
      absorbed: this.absorbedMass * 1000,    // soaked into the grounds themselves
      held: (this.absorbedMass + mb) * 1000, // what the grounds keep: soaked in, plus what sits between them
      spilled: (msp + this.lostMass) * 1000,
      // Fines in grams: still loose in the bed, riding the water, caught at the paper, and gone with lost water.
      fines: { start: loose0 * 1000, loose: loose * 1000, moving: dust * 1000, atPaper: this.finesAtPaper * 1000, lost: this.finesLost * 1000 },
      clog: this.clogFactor(),
      // CO₂ in milligrams, in the grounds at the start and still there now; in millilitres, bubbles in
      // the pores, all the gas given off so far and what has left the bed.
      co2: { start: this.gasStart * 1e6, left: gasLeft * 1e6, bubbles: bubbles * 1e6, released: this.gasReleased * 1e6, out: this.gasOutMass * 1e6, vented: this.gasVented * 1e6, froth: frothMax * 1000 },
      // Grounds in grams: lying in the bed, being carried by the water, and lost with water that left the scene.
      dry: resting > 0 ? dryM / resting : 0, // share of the grounds still dry
      crack: resting > 0 ? crackM / resting : 0, // how cracked the bed is, by mass, 0 to 1
      grounds: { bed: resting * 1000, afloat: afloat * 1000, lost: this.groundsLost * 1000, byGas: this.groundsByGas * 1000 },
      tds: ms > 0 ? ss / ms : 0,
      dripperTds: md > 0 ? sd / md : 0,
      ey: dose > 0 ? (ss * 1000) / dose : 0,
      brewTemp: md > 0 ? td / md : NaN,      // liquid in the dripper
      cupTemp: ms > 0 ? ts / ms : NaN,       // liquid in the server
      bedTemp: bedC > 0 ? heatBed / bedC : NaN,
      dripperTemp: this.bodies[0].T,
      serverTemp: this.bodies[1].T,
      // Joules above 0 °C: what started in the equipment and came in with the water, and where it is now.
      heat: { start: heat0, poured: this.heatIn, water: heatWater, bed: heatBed, equipment: heatBodies, air: this.heatToAir, lost: this.heatLost },
    };
  }
}

/**
 * A scripted three-pour recipe: bloom, then two main pours, down the centre of
 * the bed or, in 3D, circling it. Round the axis the pour stays in the centre: a
 * circling one would have to be modelled as water landing on the whole circle at
 * once, and that drives a fountain up the middle which a real circling stream does
 * not. It can stir the bloom and, in 3D, swirl the dripper. Call update() before every sim step.
 */
class AutoBrew {
  declare sim: BrewTarget;
  declare ratio: number;
  declare bloomRatio: number;
  declare flow: number;
  declare bloomUntil: number;
  declare secondAt: number;
  declare t0: number;
  declare phase: number;
  declare done: boolean;
  declare idle: number;
  declare lastServer: number;
  declare label: string;
  declare y: number;
  declare circle: Circle | null;
  declare angle: number;
  declare stir: number;
  declare swirl: 'bloom' | 'last' | null;
  declare swirlFor: number;
  declare swirlAt: number;

  constructor(sim: BrewTarget, opt: AutoBrewOptions = {}) {
    this.sim = sim;
    this.ratio = opt.ratio ?? 15;        // 15 g : 225 g
    this.bloomRatio = opt.bloomRatio ?? 3;
    this.flow = opt.flow ?? 6;
    this.bloomUntil = opt.bloomUntil ?? 40;
    this.secondAt = opt.secondAt ?? 75;
    this.t0 = sim.time;
    this.phase = 0;
    this.done = false;
    this.idle = 0;
    this.lastServer = 0;
    this.label = 'Bloom';
    const k = sim.scene.kettle;
    this.y = k ? k.y : sim.ky;
    // { radius, period }: pour in circles round the axis, spiralling in and out (3D solver only).
    this.circle = opt.circle ?? null;
    this.angle = 0;
    this.stir = opt.stir ?? 0;
    this.swirl = opt.swirl ?? null;
    this.swirlFor = opt.swirlFor ?? 3;
    this.swirlAt = -1;
  }

  target() { return this.ratio * this.sim.doseMass * 1000; }

  update(dt: number) {
    const sim = this.sim;
    const t = sim.time - this.t0;
    const poured = sim.pouredMass * 1000;
    const dose = sim.doseMass * 1000;
    const total = this.target();
    let pour = false, flow = this.flow;
    switch (this.phase) {
      case 0:
        this.label = 'Bloom'; pour = true; flow = Math.min(this.flow, 4.5);
        if (poured >= this.bloomRatio * dose) {
          this.phase = 1;
          if (this.stir > 0) sim.stir(this.stir);
          if (this.swirl === 'bloom') this.swirlAt = t + this.stir;
        }
        break;
      case 1:
        this.label = 'Bloom'; if (t >= this.bloomUntil) this.phase = 2;
        break;
      case 2:
        this.label = 'First pour'; pour = true;
        if (poured >= 0.6 * total) this.phase = 3;
        break;
      case 3:
        this.label = 'Draw down'; if (t >= this.secondAt) this.phase = 4;
        break;
      case 4:
        this.label = 'Second pour'; pour = true;
        if (poured >= total) {
          this.phase = 5;
          if (this.swirl === 'last') this.swirlAt = t;
        }
        break;
      default:
        this.label = this.done ? 'Done' : 'Draw down';
    }
    if (this.swirlAt >= 0 && t >= this.swirlAt) { sim.swirl?.(this.swirlFor); this.swirlAt = -1; }
    sim.flow = flow;
    sim.pouring = pour;
    if (this.circle && sim.is3D) {
      if (pour) this.angle += 2 * Math.PI * dt / this.circle.period;
      // The radius swings between 0.3 and 1 of the full one, about every three turns.
      const r = this.circle.radius * (0.65 + 0.35 * Math.sin(0.37 * this.angle));
      sim.setKettle(sim.x0 + r * Math.cos(this.angle), this.y, 0, r * Math.sin(this.angle));
    } else sim.setKettle(sim.x0, this.y, 0, 0);
    return pour;
  }

  /** Feed the latest stats to detect the end of the brew. */
  observe(stats: { inServer: number }, dtSince: number): void {
    if (this.phase < 5 || this.done) return;
    if (stats.inServer - this.lastServer < 0.05) this.idle += dtSince; else this.idle = 0;
    this.lastServer = stats.inServer;
    if (this.idle > 4) this.done = true;
  }
}

/** What Sim.stats() reports: masses in grams, temperatures in °C. */
export type Stats = ReturnType<Sim['stats']>;

export { Sim, AutoBrew, v60Scene, AIR, FLUID, SOLID };
