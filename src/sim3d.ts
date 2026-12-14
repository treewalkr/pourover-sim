/*
 * V60 pour-over fluid solver in three dimensions.
 *
 * The other solver (sim.ts) assumes the flow is the same all the way round the
 * dripper's axis, which makes a pour held to one side into a pour on a whole
 * circle. This one drops that assumption and solves the whole dripper:
 *
 *     du/dt + (u·∇)u = -∇p/ρ + g - (ν/K)·u        ∇·u = 0
 *
 * on a grid of cubes, so water poured on one side lands, digs and soaks in on
 * that side, and then finds its own way round. It costs a great deal more, so
 * the cells are coarser (3 mm) and it runs slower than real time.
 *
 * - Advection: APIC particles on a staggered MAC grid.
 * - Pressure:  cut-cell projection (the cone's wall is a true slope), MIC(0)-PCG.
 * - Coffee bed, grounds on the move, heat and brewing: the same models as in
 *   sim.ts, cell for cell, with six neighbours instead of four.
 * - Only the dripper is solved. What leaves the paper tip falls as drops into a
 *   server that is kept as one well-mixed pool.
 * - Not in this solver: surface tension at the free surface (the capillary
 *   suction inside the bed is), and viscosity outside the bed.
 *
 * No DOM access here: the same file runs in the browser and under Node.
 */
import { AIR, FLUID, SOLID, applyRoast, type RoastLevel } from './sim.ts';
import { kernelsWasm } from './kernels.ts';


const TAN30 = Math.tan(Math.PI / 6), COS30 = Math.cos(Math.PI / 6);
const W_MIN = 0.02;       // face fractions below this are treated as closed
const PERM_REF = 5.2e-10; // m²: the medium grind that extraction rate and fines share are quoted for
const GOLDEN = 0.6180339887498949, GOLDEN_ANGLE = 2.399963229728653;

// The hot loops also exist as WebAssembly (rust/src/lib.rs, built into kernels.ts). They give the
// same numbers as the JavaScript here, bit for bit, two to four times faster. Without them
// (no WebAssembly, or kernels: false) the JavaScript runs instead.
let kernelModule: WebAssembly.Module | null = null;
let kernelsReady: Promise<boolean> = Promise.resolve(false);
if (kernelsWasm && typeof WebAssembly === 'object') {
  let bytes: Uint8Array<ArrayBuffer> | null = null;
  try {
    bytes = typeof Buffer === 'function' ? Buffer.from(kernelsWasm, 'base64') : Uint8Array.from(atob(kernelsWasm), (ch) => ch.charCodeAt(0));
    kernelModule = new WebAssembly.Module(bytes);
    kernelsReady = Promise.resolve(true);
  } catch (e) {
    // Some browsers only compile small modules synchronously; the page waits for this instead.
    if (bytes) kernelsReady = WebAssembly.compile(bytes).then((m) => { kernelModule = m; return true; }, () => false);
  }
}
// Arrays the sort in separate() reorders.
const PERMUTED = ['px', 'py', 'pz', 'pvx', 'pvy', 'pvz', 'pc', 'pf', 'pg', 'pga', 'pgs', 'pm', 'pT'] as const;

/** The parts of the scene this solver reads (v60Scene() in sim.ts gives all of them). */
export interface Scene3D {
  cx: number;
  height: number;
  bedDepth: number;
  cone: { rOut: number; rLip: number; rTop: number; yOut: number; yTop: number };
  kettle?: { x: number; y: number } | null;
  server?: { x0: number; x1: number; floor: number } | null;
  coneRadius(y: number): number;
  bedVolume?(): number;
}

/** Everything Sim3D's constructor can be told; anything left out takes the default. */
export interface Sim3DOptions {
  h?: number; gravity?: number; nu?: number; ppc?: number; maxParticles?: number;
  cfl?: number; dtMax?: number; dtMin?: number; pcgMaxIter?: number; pcgTol?: number; pcgAbsTol?: number; separateEvery?: number;
  perm?: number; porosity?: number; swell?: number; absorbRatio?: number; capEntry?: number; capDry?: number;
  finesShare?: number; finesPickup?: number; clogGain?: number;
  erosion?: number; erodeSpeed?: number; loadMax?: number; groundsSettle?: number;
  cSat?: number; kEx?: number; kSurf?: number;
  kettleTemp?: number; ambient?: number; hAir?: number; hWall?: number; hOut?: number; extractEa?: number;
  /** Days since roasting, CO₂ of a fresh roast (kg/kg) and s for wet grounds to give it off (see sim.ts). */
  roastDays?: number; co2Fresh?: number; gasTau?: number; gasEa?: number; gasPush?: number; clumps?: number; clumpSlow?: number; cracks?: number; crackHeal?: number; stirDepth?: number; stirSpeed?: number; swirlRadius?: number; swirlRate?: number; ventStir?: number; frothTau?: number; frothTauDry?: number;
  /** Roast level (default medium; see ROASTS in sim.ts). */
  roast?: RoastLevel;
  /** How much of their own volume bubbles push the grounds apart by (see sim.ts). */
  dome?: number;
  dripperC?: number; serverC?: number; flow?: number;
  /** Use the WebAssembly loops when they are available (default true). */
  kernels?: boolean;
}

/** A lumped body (the dripper or the server) that trades heat with the water and the room. */
export interface Body { name: string; C: number; area: number; T: number }

/** What stats() reports. Masses in grams, temperatures in °C, heat in joules. */
export interface Stats3D {
  time: number; particles: number; dose: number; poured: number;
  inDripper: number; inBed: number; inServer: number; absorbed: number; held: number; spilled: number;
  fines: { start: number; loose: number; moving: number; atPaper: number; lost: number };
  clog: number;
  /** CO₂ in mg, in the grounds at the start and now; in mL, bubbles in the pores, all given off, and gone out of the bed. */
  co2: { start: number; left: number; bubbles: number; released: number; out: number; vented: number; froth: number };
  grounds: { bed: number; afloat: number; lost: number; byGas: number };
  dry: number;
  crack: number;
  tds: number; dripperTds: number; ey: number;
  brewTemp: number; cupTemp: number; bedTemp: number; dripperTemp: number; serverTemp: number;
  heat: { start: number; poured: number; water: number; bed: number; equipment: number; air: number; lost: number };
}

/** The WebAssembly exports (rust/src/lib.rs). Every argument is a number: sizes, constants or byte offsets into memory. */
interface Kernels {
  p2g(...args: number[]): void;
  /** Returns the square of the fastest particle speed. */
  g2p(...args: number[]): number;
  collide_all(...args: number[]): void;
  sort_cells(...args: number[]): void;
  permute32(...args: number[]): void;
  permute64(...args: number[]): void;
  relax(...args: number[]): void;
  extrapolate(...args: number[]): void;
  /** Returns the number of iterations taken. */
  pcg(...args: number[]): number;
  advect_move(...args: number[]): void;
}
const KERNEL_NAMES = ['p2g', 'g2p', 'collide_all', 'sort_cells', 'permute32', 'permute64', 'relax', 'extrapolate', 'pcg', 'advect_move'] as const;

/** Check an instance exports every kernel before treating it as one. */
function asKernels(exports: WebAssembly.Exports): Kernels {
  for (const name of KERNEL_NAMES) if (typeof exports[name] !== 'function') throw new Error(`kernel ${name} missing`);
  return exports as unknown as Kernels;
}

/** The pressure solve's work arrays, each one longer than the grid (see _alloc). */
interface SolverArrays {
  d: Float64Array; ax: Float64Array; ay: Float64Array; az: Float64Array; axl: Float64Array; ayd: Float64Array; azb: Float64Array;
  r: Float64Array; z: Float64Array; s: Float64Array; q: Float64Array; x: Float64Array; pre: Float64Array;
  pl: Float64Array; pd: Float64Array; pb: Float64Array; pr: Float64Array; pu: Float64Array; pf: Float64Array;
  iL: Int32Array; iR: Int32Array; iD: Int32Array; iU: Int32Array; iB: Int32Array; iF: Int32Array;
}

type ArrayView = Float64Array | Float32Array | Int32Array | Uint8Array;
/** Per-particle arrays that separate() swaps with a spare of the same kind. */
type SwapKey = typeof PERMUTED[number] | 'C' | 'pcell';
type BackArrays = { [K in SwapKey]?: Sim3D[K] };

function isArrayView(v: unknown): v is ArrayView {
  return v instanceof Float64Array || v instanceof Float32Array || v instanceof Int32Array || v instanceof Uint8Array;
}
/** A new zeroed array of the same kind as `a`, `length` long. */
function blankLike(a: ArrayView, length: number): ArrayView {
  if (a instanceof Float64Array) return new Float64Array(length);
  if (a instanceof Float32Array) return new Float32Array(length);
  if (a instanceof Int32Array) return new Int32Array(length);
  return new Uint8Array(length);
}
/** An array of the same kind and length as `a`, laid over `buffer` from byte `at`. */
function viewLike(a: ArrayView, buffer: ArrayBuffer, at: number): ArrayView {
  if (a instanceof Float64Array) return new Float64Array(buffer, at, a.length);
  if (a instanceof Float32Array) return new Float32Array(buffer, at, a.length);
  if (a instanceof Int32Array) return new Int32Array(buffer, at, a.length);
  return new Uint8Array(buffer, at, a.length);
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

/** Add a particle's value (with its gradient, per cell) to the eight grid points around it. */
function splat(a: Float64Array, ma: Float64Array, b: number, sy: number, sz: number, tx: number, ty: number, tz: number,
  m: number, val: number, gx: number, gy: number, gz: number): void {
  const x0 = -tx * gx, x1 = x0 + gx, y0 = -ty * gy, y1 = y0 + gy, z0 = -tz * gz, z1 = z0 + gz;
  const sx = 1 - tx, s2 = 1 - ty, m0 = m * (1 - tz), m1 = m * tz;
  let w = m0 * sx * s2; a[b] += w * (val + x0 + y0 + z0); ma[b] += w;
  w = m0 * tx * s2; a[b + 1] += w * (val + x1 + y0 + z0); ma[b + 1] += w;
  w = m0 * sx * ty; a[b + sy] += w * (val + x0 + y1 + z0); ma[b + sy] += w;
  w = m0 * tx * ty; a[b + sy + 1] += w * (val + x1 + y1 + z0); ma[b + sy + 1] += w;
  const c = b + sz;
  w = m1 * sx * s2; a[c] += w * (val + x0 + y0 + z1); ma[c] += w;
  w = m1 * tx * s2; a[c + 1] += w * (val + x1 + y0 + z1); ma[c + 1] += w;
  w = m1 * sx * ty; a[c + sy] += w * (val + x0 + y1 + z1); ma[c + sy] += w;
  w = m1 * tx * ty; a[c + sy + 1] += w * (val + x1 + y1 + z1); ma[c + sy + 1] += w;
}

/** Read a grid field at a point; its gradient (per cell) is left in GX, GY, GZ. */
let GX = 0, GY = 0, GZ = 0;
function gather(a: Float64Array | Float32Array, b: number, sy: number, sz: number, tx: number, ty: number, tz: number): number {
  const c = b + sz;
  const a000 = a[b], a100 = a[b + 1], a010 = a[b + sy], a110 = a[b + sy + 1];
  const a001 = a[c], a101 = a[c + 1], a011 = a[c + sy], a111 = a[c + sy + 1];
  const sx = 1 - tx, s2 = 1 - ty, s3 = 1 - tz;
  const c00 = a000 * sx + a100 * tx, c10 = a010 * sx + a110 * tx, c01 = a001 * sx + a101 * tx, c11 = a011 * sx + a111 * tx;
  const c0 = c00 * s2 + c10 * ty, c1 = c01 * s2 + c11 * ty;
  GX = ((a100 - a000) * s2 + (a110 - a010) * ty) * s3 + ((a101 - a001) * s2 + (a111 - a011) * ty) * tz;
  GY = (c10 - c00) * s3 + (c11 - c01) * tz;
  GZ = c1 - c0;
  return c0 * s3 + c1 * tz;
}

class Sim3D<S extends Scene3D = Scene3D> {
  declare scene: S;
  declare is3D: true;
  declare h: number;
  declare ih: number;
  declare wallT: number;
  declare nx: number;
  declare nz: number;
  declare x0: number;
  declare ox: number;
  declare oz: number;
  declare oy: number;
  declare ny: number;
  declare xoff: number;
  declare zoff: number;
  declare g: number;
  declare nu: number;
  declare rho: number;
  declare ppc: number;
  declare maxPerCell: number;
  declare maxP: number;
  declare cfl: number;
  declare dtMax: number;
  declare dtMin: number;
  declare pcgMaxIter: number;
  declare pcgTol: number;
  declare pcgAbsTol: number;
  declare separateEvery: number;
  declare rc: number;
  declare driftStart: number;
  declare driftK: number;
  declare sparseStart: number;
  declare sparseK: number;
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
  declare kz: number;
  declare kr: number;
  declare ky: number;
  declare kyIn: number;
  declare flow: number;
  declare streamR: number;
  declare spoutAngle: number;
  declare pouring: boolean;
  declare serverR: number;
  declare serverFloor: number;
  declare maxDrips: number;
  declare K: Kernels | null;
  declare cAxis: number;
  declare sy: number;
  declare sz: number;
  declare N: number;
  declare u: Float64Array;
  declare v: Float64Array;
  declare w: Float64Array;
  declare mu: Float64Array;
  declare mv: Float64Array;
  declare mw: Float64Array;
  declare wu: Float32Array;
  declare wv: Float32Array;
  declare ww: Float32Array;
  declare au: Float64Array;
  declare av: Float64Array;
  declare aw: Float64Array;
  declare tu: Float64Array;
  declare tv: Float64Array;
  declare tw: Float64Array;
  declare validU: Uint8Array;
  declare validV: Uint8Array;
  declare validW: Uint8Array;
  declare phi: Float32Array;
  declare type: Uint8Array;
  declare solid: Uint8Array;
  declare cut: Uint8Array;
  declare conn: Uint8Array;
  declare open: Float32Array;
  declare cnt: Int32Array;
  declare dens: Float32Array;
  declare p: Float64Array;
  declare pStamp: Int32Array;
  declare capSelf: Float64Array;
  declare capList: Int32Array;
  declare nCap: number;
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
  declare swirlLeft: number;
  declare swirlOn: number;
  declare swirlAngle: number;
  declare swirlRadius: number;
  declare swirlRate: number;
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
  declare pz: Float32Array;
  declare pvx: Float32Array;
  declare pvy: Float32Array;
  declare pvz: Float32Array;
  declare C: Float32Array;
  declare pc: Float32Array;
  declare pf: Float32Array;
  declare pg: Float64Array;
  declare pga: Float64Array;
  declare pgs: Float64Array;
  declare pm: Float64Array;
  declare pT: Float64Array;
  declare ps: Float32Array;
  declare pv0: Float64Array;
  declare pip: Float32Array;
  declare rowI0: Int32Array;
  declare rowI1: Int32Array;
  declare rowK0: Int32Array;
  declare rowK1: Int32Array;
  declare j0: number;
  declare j1: number;
  declare cellStart: Int32Array;
  declare sorted: Int32Array;
  declare pcell: Int32Array;
  declare dx: Float32Array;
  declare dy: Float32Array;
  declare dz: Float32Array;
  declare dvy: Float32Array;
  declare dm: Float64Array;
  declare dc: Float32Array;
  declare dT: Float32Array;
  declare nDrips: number;
  declare _back: BackArrays | null;
  declare memory?: WebAssembly.Memory;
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
  declare emitAng: number;
  declare sinceSeparate: number;
  declare pouredMass: number;
  declare absorbedMass: number;
  declare lostMass: number;
  declare soluteLost: number;
  declare heatIn: number;
  declare heatToAir: number;
  declare heatLost: number;
  declare finesLost: number;
  declare server: { mass: number; solute: number; heat: number };
  declare rand: () => number;
  declare _spanA?: [Int32Array, Int32Array, Int32Array, Int32Array];
  declare _ahead?: number[];
  declare _wall: Float64Array;
  declare _solver: Int32Array;

  constructor(scene: S, opt: Sim3DOptions = {}) {
    this.scene = scene;
    this.is3D = true;
    const h = this.h = opt.h ?? 0.003;
    this.ih = 1 / h;
    const cone = scene.cone;
    // The wall is at least 1.8 cells thick here, so that no cell can reach round it.
    this.wallT = Math.max(3.5e-3, 1.8 * h);
    const half = cone.rTop + this.wallT / COS30 + 2 * h;
    // The axis runs through the middle of the centre column of cells.
    this.nx = this.nz = 2 * Math.ceil(half / h) + 1;
    this.x0 = scene.cx;                          // scene x of the axis
    this.ox = scene.cx - this.nx * h / 2;        // scene position of the grid's corner
    this.oz = -this.nz * h / 2;
    this.oy = cone.yOut - 4 * h;                 // four rows of air under the paper tip
    this.ny = Math.ceil((scene.height - this.oy) / h);
    this.xoff = this.nx * h / 2;                 // grid position of the axis
    this.zoff = this.nz * h / 2;

    // Fluid
    this.g = opt.gravity ?? 9.81;
    this.nu = opt.nu ?? 3.1e-7;        // water at ~93 °C, m²/s (used for the drag in the bed)
    this.rho = 1000;
    this.ppc = opt.ppc ?? 8;           // particles per cell at rest density
    this.maxPerCell = 2 * this.ppc;
    this.maxP = opt.maxParticles ?? 160000;

    // Numerics
    this.cfl = opt.cfl ?? 2.0;
    this.dtMax = opt.dtMax ?? 1.6 * h;
    this.dtMin = opt.dtMin ?? 2e-4;
    this.pcgMaxIter = opt.pcgMaxIter ?? 100;
    this.pcgTol = opt.pcgTol ?? 1e-4;
    this.pcgAbsTol = opt.pcgAbsTol ?? 3e-5;
    this.separateEvery = opt.separateEvery ?? 0.01;
    this.rc = 0.1 * h;                 // particle–wall clearance
    this.driftStart = 1.10; this.driftK = 0.25;
    this.sparseStart = 0.90; this.sparseK = 0.25;

    // Coffee bed (see sim.ts for what each of these stands for)
    this.perm = opt.perm ?? PERM_REF;
    this.bulkDensity = 400;
    this.porosity = opt.porosity ?? 0.42;
    this.swell = opt.swell ?? 0.07;
    this.absorbRatio = opt.absorbRatio ?? 1.0;
    this.absorbTau = 0.12;
    this.capEntry = opt.capEntry ?? 1200;
    this.capDry = opt.capDry ?? 400;
    this.finesShare = opt.finesShare ?? 0.03;
    this.finesPickup = opt.finesPickup ?? 1.0;
    this.finesSpeed = 0.005;
    this.clogGain = opt.clogGain ?? 40;
    this.clogDepth = 6e-3;
    this.erosion = opt.erosion ?? 0.05;
    this.erodeSpeed = opt.erodeSpeed ?? 0.05;
    this.loadMax = opt.loadMax ?? 0.08;
    this.groundsSettle = opt.groundsSettle ?? 0.01;
    this.groundsFall = 0.05;
    this.groundsSlide = 0.03;
    this.maxYield = 0.28;
    this.cSat = opt.cSat ?? 0.09;
    this.kEx = opt.kEx ?? 0.034;
    this.kSurf = opt.kSurf ?? 0.3;
    this.kMix = 0.04;

    // Heat
    this.refTemp = 93;
    this.kettleTemp = opt.kettleTemp ?? 93;
    this.ambient = opt.ambient ?? 22;
    this.cw = 4186;
    this.cCoffee = 1700;
    this.hAir = opt.hAir ?? 50;
    this.hWall = opt.hWall ?? 300;
    this.hOut = opt.hOut ?? 10;
    this.tauBed = 0.3;
    this.kMixT = 0.1;
    this.extractEa = opt.extractEa ?? 25000;
    // Bloom gas (see sim.ts).
    this.roastDays = opt.roastDays ?? 14;
    this.co2Fresh = opt.co2Fresh ?? 0.007; // kg CO₂ per kg, just roasted and ground medium (Wang & Lim 2014, less 26–59 % lost grinding)
    this.co2Age = 14;
    this.gasTau = opt.gasTau ?? 8; this.gasEa = opt.gasEa ?? 73600;
    this.gasPush = opt.gasPush ?? 0.3;
    this.clumps = opt.clumps ?? 0.15; this.clumpSlow = opt.clumpSlow ?? 1000;
    this.cracks = opt.cracks ?? 0.02; this.crackHeal = opt.crackHeal ?? 60; this.crackPerm = 5;
    this.stirLeft = 0; this.stirDepth = opt.stirDepth ?? 0.01; this.stirSpeed = opt.stirSpeed ?? 0.1; this.stirTau = 0.3;
    this.knockSpeed = this.erodeSpeed; this.knockDepth = 0.005; this.knockTau = 0.5;
    // Swirling the dripper: its hand moves it round a small circle, which in the dripper's own frame
    // is a sideways pull of r ω² turning with it. A short spin at the end barely changes the
    // extraction here, as Barista Hustle found side by side ("The Rao Spin"; the extraction their
    // baristas settled on over months was a point higher). It does not change the drawdown here,
    // where real ones may shorten it (Barista Hustle: 260 s to 220 s) or, spun long, lengthen it
    // (Gagné 2019, one brewer: +50 s), as there is no sorting of fines by size and no flow out
    // through the paper above the bed.
    this.swirlLeft = 0; this.swirlOn = 0; this.swirlAngle = 0;
    this.swirlRadius = opt.swirlRadius ?? 0.01; // m
    this.swirlRate = opt.swirlRate ?? 1.5;      // turns a second
    this.bubbleRise = 0.2;
    this.ventStir = opt.ventStir ?? 5;
    this.frothTau = opt.frothTau ?? 8; this.frothTauDry = opt.frothTauDry ?? 5;
    this.gasRise = 0.001;
    this.ventTau = 0.5;
    this.dome = opt.dome ?? 1;
    this.domeFree = 0.1;
    this.bubbleMax = 0.5;
    this.roastBase = { kEx: this.kEx, co2Fresh: this.co2Fresh, finesShare: this.finesShare };
    applyRoast(this, opt.roast ?? 'medium');
    this.bodies = [
      { name: 'dripper', C: opt.dripperC ?? 150, area: 0.021, T: this.ambient },
      { name: 'server', C: opt.serverC ?? 250, area: 0.029, T: this.ambient },
    ];

    // Kettle
    this.kx = scene.kettle ? scene.kettle.x : this.x0;
    this.kz = 0;
    this.kr = Math.abs(this.kx - this.x0);
    this.ky = scene.kettle ? scene.kettle.y : scene.height * 0.85;
    this.kyIn = this.ky;
    this.flow = opt.flow ?? 6;
    this.streamR = 1.6e-3;
    this.spoutAngle = 0;
    this.pouring = false;

    // The server under the dripper: one pool, fed by the drops that fall from the paper.
    const sv = scene.server;
    this.serverR = sv ? (sv.x1 - sv.x0) / 2 : 0.042;
    this.serverFloor = sv ? sv.floor : 0.011;
    this.maxDrips = 6000;

    this._alloc();
    this.K = null;
    if ((opt.kernels ?? true) && kernelModule) this._useKernels();
    this.cAxis = ((this.nx - 1) >> 1) + ((this.nz - 1) >> 1) * this.sz; // the column of cells the axis runs through
    this.buildGeometry();
    this.buildBed();
    this.reset();
  }

  _alloc() {
    const { nx, ny, nz, maxP } = this;
    // One padded index for everything: cell (i, j, k), its left, lower and back faces, and its lowest corner.
    const sy = this.sy = nx + 1, sz = this.sz = sy * (ny + 1), N = this.N = sz * (nz + 1);
    const f64 = () => new Float64Array(N), f32 = () => new Float32Array(N), u8 = () => new Uint8Array(N);
    this.u = f64(); this.v = f64(); this.w = f64();
    this.mu = f64(); this.mv = f64(); this.mw = f64();
    this.wu = f32(); this.wv = f32(); this.ww = f32();       // open share of each face
    this.au = f64(); this.av = f64(); this.aw = f64();       // matrix weights
    this.tu = f64(); this.tv = f64(); this.tw = f64();       // β of each face
    this.validU = u8(); this.validV = u8(); this.validW = u8();
    this.phi = f32();
    this.type = u8(); this.solid = u8(); this.cut = u8(); this.conn = u8();
    this.open = f32();
    this.cnt = new Int32Array(N);
    this.dens = f32();
    this.p = f64();
    this.pStamp = new Int32Array(N);
    this.capSelf = f64(); this.capList = new Int32Array(N); this.nCap = 0;
    this.fluidList = new Int32Array(N); this.nFluid = 0;
    this.cidx = new Int32Array(N).fill(-1);
    const M = N + 1;
    const v64 = () => new Float64Array(M), i32 = () => new Int32Array(M);
    this.sv = { d: v64(), ax: v64(), ay: v64(), az: v64(), axl: v64(), ayd: v64(), azb: v64(),
                r: v64(), z: v64(), s: v64(), q: v64(), x: v64(), pre: v64(),
                pl: v64(), pd: v64(), pb: v64(), pr: v64(), pu: v64(), pf: v64(),
                iL: i32(), iR: i32(), iD: i32(), iU: i32(), iB: i32(), iF: i32() };

    // The coffee bed
    this.gMax = f64(); this.bedMass = f64(); this.bedMass0 = f64();
    this.soaked = f64(); this.sol = f64();
    this.fines = f64(); this.fines0 = f64();
    this.bedT = f64();
    this.theta = f32(); this.bedCell = u8(); this.wet = f32();
    this.visc = f32(); this.slow = f32().fill(1);
    this.por = f32().fill(1); this.ipor = f32().fill(1);
    this.satNorm = f32();
    this.tip = u8();
    this.clump = u8();                       // 1 where the grounds are clumped and slow to wet
    this.crack = f32();                      // how cracked the grounds are, 0 to 1
    this.gas = f64(); this.bub = f32();      // CO₂ still in the grounds (kg), and the pore share its bubbles take
    this.gasV = f64(); this.vent = f32();    // m³ of bubbles in each cell's pores, and the gas leaving through the top of it
    this.froth = new Float32Array(sy * (nz + 1)); this.frothTop = new Int32Array(sy * (nz + 1)).fill(-1); // froth on each column (m thick), and its top bed cell
    this.knock = new Float32Array(sy * (nz + 1)); // fastest water over the bed this step, by column (m/s)
    this.stirFloor = new Int32Array(sy * (nz + 1)).fill(-1); // lowest row a spoon stir reaches, by column
    this.bedList = new Int32Array(N); this.nBed = 0;
    this.bufG = f64(); this.bufA = f64(); this.bufS = f64(); this.bufH = f64(); this.bufM = f64();
    this.bufList = new Int32Array(N);

    // Particles
    const p32 = () => new Float32Array(maxP), p64 = () => new Float64Array(maxP);
    this.px = p32(); this.py = p32(); this.pz = p32();
    this.pvx = p32(); this.pvy = p32(); this.pvz = p32();
    this.C = new Float32Array(9 * maxP);   // velocity gradient each particle carries (APIC)
    this.pc = p32(); this.pf = p32();
    this.pg = p64(); this.pga = p64(); this.pgs = p64();
    this.pm = p64(); this.pT = p64();
    this.ps = p32();
    this.pv0 = p64(); this.pip = p32();    // speed before the move, and 1/porosity where it started (advect)

    // Per-row box of cells that can hold liquid this step.
    this.rowI0 = new Int32Array(ny); this.rowI1 = new Int32Array(ny);
    this.rowK0 = new Int32Array(ny); this.rowK1 = new Int32Array(ny);
    this.j0 = 1; this.j1 = 0;

    this.cellStart = new Int32Array(N + 1);
    this.sorted = new Int32Array(maxP);
    this.pcell = new Int32Array(maxP);

    // Drops on their way from the paper to the server (scene coordinates).
    const D = this.maxDrips;
    this.dx = new Float32Array(D); this.dy = new Float32Array(D); this.dz = new Float32Array(D);
    this.dvy = new Float32Array(D); this.dm = new Float64Array(D); this.dc = new Float32Array(D); this.dT = new Float32Array(D);
    this.nDrips = 0;
  }

  /**
   * Move every array into WebAssembly memory, so the kernels and this code share them.
   * The memory is sized once and never grows (growing would detach the arrays).
   */
  _useKernels() {
    if (!kernelModule) return;
    // Every typed array is reached by name here, so `this` and the solver's arrays are read as plain records.
    const self = this as unknown as Record<string, unknown>;
    const slots: [Record<string, unknown>, string, ArrayView][] = [];
    for (const obj of [self, this.sv as unknown as Record<string, unknown>]) {
      for (const key of Object.keys(obj)) { const a = obj[key]; if (isArrayView(a)) slots.push([obj, key, a]); }
    }
    const B: Record<string, unknown> = this._back = {};
    for (const key of [...PERMUTED, 'C', 'pcell'] as const) slots.push([B, key, blankLike(this[key], this[key].length)]);
    const wall = new Float64Array(13), solver = new Int32Array(25);
    slots.push([self, '_wall', wall], [self, '_solver', solver]);
    let bytes = 0;
    for (const [, , a] of slots) bytes += (a.byteLength + 15) & ~15;
    let K: Kernels, memory: WebAssembly.Memory, at: number;
    try {
      const probe = new WebAssembly.Instance(kernelModule, { env: { memory: new WebAssembly.Memory({ initial: 17 }) } });
      const heapBase = probe.exports.__heap_base;
      if (!(heapBase instanceof WebAssembly.Global)) throw new Error('no __heap_base');
      at = (heapBase.value + 15) & ~15;
      const pages = Math.ceil((at + bytes) / 65536);
      memory = new WebAssembly.Memory({ initial: pages, maximum: pages });
      K = asKernels(new WebAssembly.Instance(kernelModule, { env: { memory } }).exports);
    } catch (e) {
      this._back = null; // out of memory, or no WebAssembly after all: stay in JavaScript
      return;
    }
    for (const [obj, key, a] of slots) {
      const view = viewLike(a, memory.buffer, at);
      view.set(a);
      obj[key] = view;
      at += (a.byteLength + 15) & ~15;
    }
    const cone = this.scene.cone;
    this._wall.set([this.ox, this.oy, this.oz, this.x0, cone.rOut, cone.yOut, cone.yTop, this.wallT, TAN30, COS30, this.rc, this.h, this.ih]);
    const sv = this.sv;
    this._solver.set(['d', 'ax', 'ay', 'az', 'axl', 'ayd', 'azb', 'r', 'z', 's', 'q', 'x', 'pre', 'pl', 'pd', 'pb', 'pr', 'pu', 'pf',
      'iL', 'iR', 'iD', 'iU', 'iB', 'iF'].map((k) => sv[k as keyof SolverArrays].byteOffset));
    this.K = K;
    this.memory = memory;
  }

  /** Push every particle out of the wall; `clamp` also keeps them inside the grid. */
  _collideAll(clamp: boolean): void {
    const n = this.n, K = this.K;
    const lo = 1.5 * this.h + 1e-6, hiX = this.nx * this.h - lo, hiY = this.ny * this.h - lo, hiZ = this.nz * this.h - lo;
    if (K) {
      K.collide_all(this._wall.byteOffset, n, this.phi.byteOffset, this.sy, this.sz, this.px.byteOffset, this.py.byteOffset, this.pz.byteOffset,
        this.pvx.byteOffset, this.pvy.byteOffset, this.pvz.byteOffset, clamp ? 1 : 0, lo, hiX, hiY, hiZ);
      return;
    }
    for (let p = 0; p < n; p++) {
      this.collide(p);
      if (!clamp) continue;
      const X = this.px, Y = this.py, Z = this.pz;
      if (X[p] < lo) X[p] = lo; else if (X[p] > hiX) X[p] = hiX;
      if (Y[p] < lo) Y[p] = lo; else if (Y[p] > hiY) Y[p] = hiY;
      if (Z[p] < lo) Z[p] = lo; else if (Z[p] > hiZ) Z[p] = hiZ;
    }
  }

  /** Distance to the nearest wall at a scene position: positive in the open, negative inside the dripper's wall. */
  sdf(x: number, y: number, z: number): number {
    const cone = this.scene.cone;
    const r = Math.sqrt((x - this.x0) * (x - this.x0) + z * z);
    const din = (cone.rOut + (y - cone.yOut) * TAN30 - r) * COS30;
    let d = din > -this.wallT - din ? din : -this.wallT - din;
    // The wall runs from the paper's opening up to the rim.
    if (y - cone.yTop > d) d = y - cone.yTop;
    if (cone.yOut - y > d) d = cone.yOut - y;
    return d;
  }

  /** Sample the wall distance on grid corners and work out how open each face and cell is. */
  buildGeometry() {
    const { nx, ny, nz, h, sy, sz, phi, wu, wv, ww, solid, cut, open, conn, ox, oy, oz } = this;
    for (let k = 0; k <= nz; k++) for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) {
      phi[i + j * sy + k * sz] = this.sdf(ox + i * h, oy + j * h, oz + k * h);
    }
    const S = 5, d = h / S;
    // Open share of a square face with corner (x, y, z), spanned by two axes (0: x, 1: y, 2: z).
    const face = (c: number, o1: number, o2: number, x: number, y: number, z: number, a1: number, a2: number): number => {
      const p0 = phi[c], p1 = phi[c + o1], p2 = phi[c + o2], p3 = phi[c + o1 + o2];
      const lo = Math.min(p0, p1, p2, p3), hi = Math.max(p0, p1, p2, p3);
      if (lo > 0.75 * h) return 1;
      if (hi < -0.75 * h) return 0;
      let n = 0;
      for (let b = 0; b < S; b++) for (let a = 0; a < S; a++) {
        const s = (a + 0.5) * d, t = (b + 0.5) * d;
        const X = x + (a1 === 0 ? s : a2 === 0 ? t : 0), Y = y + (a1 === 1 ? s : a2 === 1 ? t : 0), Z = z + (a1 === 2 ? s : a2 === 2 ? t : 0);
        if (this.sdf(X, Y, Z) > 0) n++;
      }
      const f = n / (S * S);
      return f < W_MIN ? 0 : f;
    };
    wu.fill(0); wv.fill(0); ww.fill(0);
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + j * sy + k * sz, x = ox + i * h, y = oy + j * h, z = oz + k * h;
      wu[c] = face(c, sy, sz, x, y, z, 1, 2);
      wv[c] = face(c, 1, sz, x, y, z, 0, 2);
      ww[c] = face(c, 1, sy, x, y, z, 0, 1);
    }
    for (let pass = 0; pass < 2; pass++) {
      for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const c = i + j * sy + k * sz;
        const sum = wu[c] + wu[c + 1] + wv[c] + wv[c + sy] + ww[c] + ww[c + sz];
        if (sum < 0.08) {
          solid[c] = 1;
          wu[c] = wu[c + 1] = wv[c] = wv[c + sy] = ww[c] = ww[c + sz] = 0;
        } else solid[c] = 0;
        // Which neighbours this cell can see through an open face: left, right, down, up, back, front.
        conn[c] = (i > 0 && wu[c] > 0.1 ? 1 : 0) | (i < nx - 1 && wu[c + 1] > 0.1 ? 2 : 0) |
                  (j > 0 && wv[c] > 0.1 ? 4 : 0) | (j < ny - 1 && wv[c + sy] > 0.1 ? 8 : 0) |
                  (k > 0 && ww[c] > 0.1 ? 16 : 0) | (k < nz - 1 && ww[c + sz] > 0.1 ? 32 : 0);
        cut[c] = !solid[c] && Math.min(wu[c], wu[c + 1], wv[c], wv[c + sy], ww[c], ww[c + sz]) < 1 ? 1 : 0;
      }
    }
    // Open share of each cell's volume.
    const V = 4, dv = h / V;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + j * sy + k * sz;
      if (solid[c]) { open[c] = 0; continue; }
      if (!cut[c]) { open[c] = 1; continue; }
      let n = 0;
      for (let a = 0; a < V; a++) for (let b = 0; b < V; b++) for (let e = 0; e < V; e++) {
        if (this.sdf(ox + (i + (a + 0.5) / V) * h, oy + (j + (b + 0.5) / V) * h, oz + (k + (e + 0.5) / V) * h) > 0) n++;
      }
      open[c] = Math.max(0.05, n / (V * V * V));
    }
    void dv;
  }

  /** Lay the grounds out and work out what each cell could hold. */
  buildBed() {
    const { nx, ny, nz, h, sy, sz, scene, gMax, bedMass0, solid, cut, open, ox, oy, oz } = this;
    const cone = scene.cone;
    this.bedAlpha = this.nu / this.perm;
    this.grind = Math.sqrt(PERM_REF / this.perm);
    gMax.fill(0); bedMass0.fill(0);
    const jLow = 4, depth = scene.bedDepth;
    let dose = 0, jTop = jLow;
    for (let k = 0; k < nz; k++) for (let j = jLow; j < ny; j++) for (let i = 0; i < nx; i++) {
      const c = i + j * sy + k * sz;
      if (solid[c]) continue;
      const x = ox + (i + 0.5) * h, y = oy + (j + 0.5) * h, z = oz + (k + 0.5) * h;
      const r = Math.sqrt((x - this.x0) * (x - this.x0) + z * z);
      if (y >= cone.yTop || r >= scene.coneRadius(y) + 0.5 * h) continue;
      gMax[c] = this.bulkDensity * h * h * h * open[c];
      if (y < cone.yOut + depth) {
        bedMass0[c] = gMax[c]; dose += gMax[c];
        if (j > jTop) jTop = j;
      }
    }
    // Pin the dose to the exact bed volume so it does not drift with grid resolution.
    const exact = scene.bedVolume ? scene.bedVolume() * this.bulkDensity : dose;
    const fix = dose > 0 ? exact / dose : 1;
    for (let c = 0; c < this.N; c++) { gMax[c] *= fix; bedMass0[c] *= fix; }
    // What the fill reading of a cell comes to when everything round it is full.
    const ns = 4, d = 1 / ns;
    this.satNorm.fill(0); this.tip.fill(0); this.fines0.fill(0);
    for (let k = 1; k < nz - 1; k++) for (let j = jLow; j < ny - 1; j++) for (let i = 1; i < nx - 1; i++) {
      const c = i + j * sy + k * sz;
      if (!(gMax[c] > 0)) continue;
      let walls = 0;
      for (let e = -1; e <= 1; e++) for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) { const q = c + a + b * sy + e * sz; walls += solid[q] + cut[q]; }
      let norm = 1;
      if (walls) {
        let full = 0;
        for (let e = -ns; e < ns; e++) {
          const qz = (e + 0.5) * d, wz = 1 - Math.abs(qz);
          for (let b = -ns; b < ns; b++) {
            const qy = (b + 0.5) * d, wyz = (1 - Math.abs(qy)) * wz;
            for (let a = -ns; a < ns; a++) {
              const qx = (a + 0.5) * d;
              if (this.sdf(ox + (i + 0.5 + qx) * h, oy + (j + 0.5 + qy) * h, oz + (k + 0.5 + qz) * h) > 0) full += (1 - Math.abs(qx)) * wyz;
            }
          }
        }
        norm = Math.min(full > 0 ? 1 / (full * d * d * d) : 0, 2.5);
      }
      this.satNorm[c] = norm;
      this.fines0[c] = this.finesShare * this.grind * bedMass0[c];
      this.tip[c] = (j - jLow) * h < this.clogDepth ? 1 : 0;
    }
    this.doseMass = dose > 0 ? exact : 0;
    this.jLow = jLow; this.jTop0 = jTop;
    this.bedFloor = jLow * h;
    this._resetBed();
  }

  _resetBed() {
    this.bedMass.set(this.bedMass0);
    this.soaked.fill(0);
    for (let c = 0; c < this.N; c++) this.sol[c] = this.maxYield * this.bedMass0[c];
    this.fines.set(this.fines0);
    const co2 = this.co2PerKg();
    this.co2Kg0 = co2;                 // kg/kg the grounds started with, which the release's progress is measured against
    this.gasStart = 0;
    for (let c = 0; c < this.N; c++) { this.gas[c] = co2 * this.bedMass0[c]; this.gasStart += this.gas[c]; }
    this.bub.fill(0); this.gasV.fill(0); this.vent.fill(0); this.froth.fill(0); this.crack.fill(0); this.knock.fill(0); this.stirLeft = 0; this.swirlLeft = 0;
    // The same pockets every run: a hash of the cell, against a share that falls as the gas goes.
    const share = this.clumps * Math.min(1, co2 / this.roastBase.co2Fresh);
    for (let c = 0; c < this.clump.length; c++) this.clump[c] = ((Math.imul(c + 1, 2654435761) >>> 0) / 4294967296) < share ? 1 : 0;
    this.gasReleased = 0; this.gasVented = 0; this.gasOutMass = 0;
    this.bedT.fill(this.ambient);
    this.theta.fill(0); this.bedCell.fill(0); this.wet.fill(0);
    this.por.fill(1); this.ipor.fill(1); this.visc.fill(0); this.slow.fill(1);
    this.bufG.fill(0); this.bufA.fill(0); this.bufS.fill(0); this.bufH.fill(0); this.bufM.fill(0);
    this.nBed = 0;
    this.jBedTop = this.jTop0;
    this.finesAtPaper = 0;
    this.groundsLost = 0; this.groundsByGas = 0;
    this.bedState(0);
  }

  /** Change the roast level. Rebuild the bed afterwards (see applyRoast in sim.ts). */
  setRoast(level: RoastLevel): void { applyRoast(this, level); }

  /** kg of CO₂ each kg of grounds gives off, for the roast age. A finer grind loses more of it while grinding, about 1.8× between coarse and fine. */
  co2PerKg(): number { return this.co2Fresh * Math.exp(-this.roastDays / this.co2Age) / this.grind; }

  setPermeability(K: number): void {
    this.perm = K;
    this.bedAlpha = this.nu / K;
    const grind = Math.sqrt(PERM_REF / K), f = grind / this.grind;
    this.grind = grind;
    for (let c = 0; c < this.N; c++) { this.fines0[c] *= f; this.fines[c] *= f; }
  }

  reset() {
    this.n = 0;
    this.time = 0;
    this.steps = 0;
    this.lastDt = this.dtMax;
    this.vmax = 0;
    this.pcgIters = 0;
    this.emitAcc = 0; this.emitSeq = 0; this.emitAng = 0;
    this.sinceSeparate = 0;
    this.pouredMass = 0;
    this.absorbedMass = 0;
    this.lostMass = 0;
    this.soluteLost = 0;
    this.heatIn = 0; this.heatToAir = 0; this.heatLost = 0;
    this.finesLost = 0;
    for (const b of this.bodies) b.T = this.ambient;
    this.server = { mass: 0, solute: 0, heat: 0 };
    this.nDrips = 0;
    this.rand = mulberry32(0x5eed);
    this.u.fill(0); this.v.fill(0); this.w.fill(0); this.p.fill(0);
    this.type.fill(AIR);
    this.cidx.fill(-1); this.nFluid = 0;
    this._resetBed();
  }

  /** Mass (kg) of one particle's share of a cell of water. */
  targetMass(): number { return this.rho * this.h * this.h * this.h / this.ppc; }

  sceneX(p: number): number { return this.ox + this.px[p]; }
  sceneY(p: number): number { return this.oy + this.py[p]; }
  sceneZ(p: number): number { return this.oz + this.pz[p]; }
  radius(p: number): number { const x = this.px[p] - this.xoff, z = this.pz[p] - this.zoff; return Math.sqrt(x * x + z * z); }
  /** Surface of the coffee in the server, as a height in the scene. */
  serverLevel(): number { return this.serverFloor + this.server.mass / (this.rho * Math.PI * this.serverR * this.serverR); }

  /** Put the spout at scene position (x, y), z metres in front of the middle of the dripper. */
  setKettle(x: number, y: number, _radius?: number, z: number = this.kz): void {
    const { h, scene } = this;
    const m = 3 * h + this.streamR;
    this.ky = Math.max(y, this.oy + m);
    // A spout held above the top of the scene: the stream comes in there, at the speed its fall has given it.
    this.kyIn = Math.min(this.ky, this.oy + (this.ny - 2.5) * h);
    const rMax = this.nx * h / 2 - m;
    let dx = Math.min(Math.max(x - this.x0, -rMax), rMax), dz = Math.min(Math.max(z, -rMax), rMax);
    // Lowered into the dripper, the spout has to stay clear of the paper.
    if (scene.cone && this.ky < scene.cone.yTop) {
      const rIn = Math.max(0, scene.coneRadius(this.ky) - this.streamR - 2 * h), r = Math.sqrt(dx * dx + dz * dz);
      if (r > rIn) { dx *= rIn / r; dz *= rIn / r; }
    }
    this.kx = this.x0 + dx; this.kz = dz;
    this.kr = Math.sqrt(dx * dx + dz * dz);
  }

  /** Position in grid coordinates; mass defaults to a particle's share of a cell. */
  addParticle(x: number, y: number, z: number, vx: number, vy: number, vz: number, c?: number, mass?: number): number {
    if (this.n >= this.maxP) return -1;
    const p = this.n++;
    this.px[p] = x; this.py[p] = y; this.pz[p] = z;
    this.pvx[p] = vx; this.pvy[p] = vy; this.pvz[p] = vz;
    const o = 9 * p, C = this.C;
    for (let a = 0; a < 9; a++) C[o + a] = 0;
    this.pc[p] = c || 0; this.pf[p] = 0;
    this.pg[p] = 0; this.pga[p] = 0; this.pgs[p] = 0;
    this.pm[p] = mass ?? this.targetMass();
    this.pT[p] = this.kettleTemp;
    return p;
  }

  removeParticle(p: number): void {
    const l = --this.n;
    if (p !== l) this._copyParticle(l, p);
  }

  _copyParticle(a: number, b: number): void {
    this.px[b] = this.px[a]; this.py[b] = this.py[a]; this.pz[b] = this.pz[a];
    this.pvx[b] = this.pvx[a]; this.pvy[b] = this.pvy[a]; this.pvz[b] = this.pvz[a];
    const C = this.C, oa = 9 * a, ob = 9 * b;
    for (let t = 0; t < 9; t++) C[ob + t] = C[oa + t];
    this.pc[b] = this.pc[a]; this.pf[b] = this.pf[a];
    this.pg[b] = this.pg[a]; this.pga[b] = this.pga[a]; this.pgs[b] = this.pgs[a];
    this.pm[b] = this.pm[a]; this.pT[b] = this.pT[a];
  }

  /** Seed still water in a box of the scene, wherever `inside(x, y, z)` allows (used by tests). */
  fillBox(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number,
    inside?: ((x: number, y: number, z: number) => boolean) | null, conc = 0, temp: number = this.kettleTemp): void {
    const { h, ox, oy, oz, ih, sy, sz } = this;
    const d = h / Math.cbrt(this.ppc);
    for (let z = z0 + d / 2; z < z1; z += d) for (let y = y0 + d / 2; y < y1; y += d) for (let x = x0 + d / 2; x < x1; x += d) {
      const X = x + (this.rand() - 0.5) * d * 0.5, Y = y + (this.rand() - 0.5) * d * 0.5, Z = z + (this.rand() - 0.5) * d * 0.5;
      if (inside && !inside(X, Y, Z)) continue;
      if (this.sdf(X, Y, Z) <= this.rc) continue;
      const c = (((X - ox) * ih) | 0) + (((Y - oy) * ih) | 0) * sy + (((Z - oz) * ih) | 0) * sz;
      const p = this.addParticle(X - ox, Y - oy, Z - oz, 0, 0, 0, conc, this.rho * d * d * d * this.por[c]);
      if (p >= 0) { this.pT[p] = temp; this.heatIn += this.pm[p] * this.cw * temp; }
    }
  }

  /** Pour: a round stream from the spout, straight down. */
  emit(dt: number): void {
    if (!this.pouring || this.flow <= 0) return;
    const { h, rho } = this;
    const a = this.streamR, area = Math.PI * a * a;
    const rate = this.flow * 1e-3;
    const vOut = rate / (rho * area);
    // Free fall from the spout down to where the stream enters the scene speeds it up and thins it.
    const drop = this.ky - this.kyIn;
    const v0 = drop > 0 ? Math.sqrt(vOut * vOut + 2 * this.g * drop) : vOut;
    const a2 = a * a * vOut / v0;
    this.emitAcc = Math.min(this.emitAcc + rate * dt, rate * 0.05);
    const m = Math.min(this.targetMass(), rho * Math.PI * a2 * h / 6);
    const gx = this.kx - this.ox, gz = this.kz - this.oz, gy = this.kyIn - this.oy;
    while (this.n < this.maxP && this.emitAcc >= m) {
      this.emitAcc -= m;
      this.emitSeq = (this.emitSeq + GOLDEN) % 1;
      this.emitAng += GOLDEN_ANGLE;
      const r = Math.sqrt(a2 * this.emitSeq);
      const y = gy - v0 * Math.min(dt, this.emitAcc / rate);
      this.addParticle(gx + r * Math.cos(this.emitAng), y, gz + r * Math.sin(this.emitAng), 0, -v0, 0, 0, m);
      this.pouredMass += m;
      this.heatIn += m * this.cw * this.kettleTemp;
    }
    if (v0 > this.vmax) this.vmax = v0;
  }

  suggestDt(): number {
    let dt = this.dtMax;
    const v = this.vmax + this.g * dt;
    if (v > 1e-9) dt = Math.min(dt, this.cfl * this.h / v);
    return Math.max(dt, this.dtMin);
  }

  step(dt: number): void {
    if (!(dt > 0)) dt = this.suggestDt();
    this.emit(dt);
    this.particlesToGrid();
    this.classify();
    this.heatEquipment(dt);
    this.bedState(dt);
    this.applyForces(dt);
    this.project(dt);
    this.extrapolate(this.u, this.validU);
    this.extrapolate(this.v, this.validV);
    this.extrapolate(this.w, this.validW);
    this.gridToParticles();
    this.advect(dt);
    if (this.stirLeft > 0) { this._stirMix(dt); this.stirLeft -= dt; }
    this.sinceSeparate += dt;
    if (this.sinceSeparate >= this.separateEvery) { this.separate(); this.sinceSeparate = 0; }
    else this._collideAll(false);
    this.moveDrips(dt);
    this.time += dt;
    this.lastDt = dt;
    this.steps++;
  }

  /** APIC transfer: particle momentum (with its affine field) onto the faces. */
  particlesToGrid() {
    const { ih, h, n, px, py, pz, pvx, pvy, pvz, C, pm, u, v, w, mu, mv, mw, cnt, dens, ipor, sy, sz, nx, ny, nz } = this;
    const { rowI0, rowI1, rowK0, rowK1 } = this;
    const im = 1 / (this.rho * h * h * h); // masses in units of a cell of water
    u.fill(0); v.fill(0); w.fill(0); mu.fill(0); mv.fill(0); mw.fill(0); cnt.fill(0); dens.fill(0);
    rowI0.fill(nx); rowI1.fill(-1); rowK0.fill(nz); rowK1.fill(-1);
    if (this.K) {
      this.K.p2g(n, ih, h, im, sy, sz, px.byteOffset, py.byteOffset, pz.byteOffset, pvx.byteOffset, pvy.byteOffset, pvz.byteOffset,
        C.byteOffset, pm.byteOffset, u.byteOffset, v.byteOffset, w.byteOffset, mu.byteOffset, mv.byteOffset, mw.byteOffset,
        cnt.byteOffset, dens.byteOffset, ipor.byteOffset, rowI0.byteOffset, rowI1.byteOffset, rowK0.byteOffset, rowK1.byteOffset);
    } else for (let p = 0; p < n; p++) {
      const gx = px[p] * ih, gy = py[p] * ih, gz = pz[p] * ih;
      const ci = gx | 0, cj = gy | 0, ck = gz | 0, cc = ci + cj * sy + ck * sz;
      const m = pm[p] * im;
      cnt[cc]++;
      if (ci < rowI0[cj]) rowI0[cj] = ci;
      if (ci > rowI1[cj]) rowI1[cj] = ci;
      if (ck < rowK0[cj]) rowK0[cj] = ck;
      if (ck > rowK1[cj]) rowK1[cj] = ck;
      const fx = gx - 0.5, fy = gy - 0.5, fz = gz - 0.5;
      const i1 = fx | 0, j1 = fy | 0, k1 = fz | 0, tx1 = fx - i1, ty1 = fy - j1, tz1 = fz - k1;
      const tx0 = gx - ci, ty0 = gy - cj, tz0 = gz - ck;
      {
        // `dens` is how full the space is; in the bed a little water fills a lot of it.
        const b = i1 + j1 * sy + k1 * sz, e = b + sz, md = m * ipor[cc];
        const w00 = (1 - tx1) * (1 - ty1), w10 = tx1 * (1 - ty1), w01 = (1 - tx1) * ty1, w11 = tx1 * ty1;
        const a0 = md * (1 - tz1), a1 = md * tz1;
        dens[b] += a0 * w00; dens[b + 1] += a0 * w10; dens[b + sy] += a0 * w01; dens[b + sy + 1] += a0 * w11;
        dens[e] += a1 * w00; dens[e + 1] += a1 * w10; dens[e + sy] += a1 * w01; dens[e + sy + 1] += a1 * w11;
      }
      const o = 9 * p;
      splat(u, mu, ci + j1 * sy + k1 * sz, sy, sz, tx0, ty1, tz1, m, pvx[p], C[o] * h, C[o + 1] * h, C[o + 2] * h);
      splat(v, mv, i1 + cj * sy + k1 * sz, sy, sz, tx1, ty0, tz1, m, pvy[p], C[o + 3] * h, C[o + 4] * h, C[o + 5] * h);
      splat(w, mw, i1 + j1 * sy + ck * sz, sy, sz, tx1, ty1, tz0, m, pvz[p], C[o + 6] * h, C[o + 7] * h, C[o + 8] * h);
    }
    this._dilateSpans(3);
    for (let j = this.j0; j <= this.j1; j++) {
      const i0 = rowI0[j], i1 = rowI1[j] + 1, k1 = rowK1[j] + 1;
      for (let k = rowK0[j]; k <= k1; k++) {
        let c = i0 + j * sy + k * sz;
        for (let i = i0; i <= i1; i++, c++) {
          if (mu[c] > 1e-12) u[c] /= mu[c]; else u[c] = 0;
          if (mv[c] > 1e-12) v[c] /= mv[c]; else v[c] = 0;
          if (mw[c] > 1e-12) w[c] /= mw[c]; else w[c] = 0;
        }
      }
    }
    void ny;
  }

  /** Grow each row's box by m cells in every direction and clamp to the interior. */
  _dilateSpans(m: number): void {
    const { nx, ny, nz, rowI0, rowI1, rowK0, rowK1 } = this;
    const A = this._spanA || (this._spanA = [new Int32Array(ny), new Int32Array(ny), new Int32Array(ny), new Int32Array(ny)]);
    A[0].set(rowI0); A[1].set(rowI1); A[2].set(rowK0); A[3].set(rowK1);
    let j0 = ny, j1 = -1;
    for (let j = 1; j < ny - 1; j++) {
      let a = nx, b = -1, c = nz, d = -1;
      const ja = Math.max(0, j - m), jb = Math.min(ny - 1, j + m);
      for (let jj = ja; jj <= jb; jj++) {
        if (A[0][jj] < a) a = A[0][jj];
        if (A[1][jj] > b) b = A[1][jj];
        if (A[2][jj] < c) c = A[2][jj];
        if (A[3][jj] > d) d = A[3][jj];
      }
      if (b >= a) {
        a = Math.max(1, a - m); b = Math.min(nx - 2, b + m);
        c = Math.max(1, c - m); d = Math.min(nz - 2, d + m);
        if (j < j0) j0 = j;
        j1 = j;
      }
      rowI0[j] = a; rowI1[j] = b; rowK0[j] = c; rowK1[j] = d;
    }
    rowI0[0] = nx; rowI1[0] = -1; rowK0[0] = nz; rowK1[0] = -1;
    rowI0[ny - 1] = nx; rowI1[ny - 1] = -1; rowK0[ny - 1] = nz; rowK1[ny - 1] = -1;
    this.j0 = j0; this.j1 = j1;
  }

  /** Decide which cells the pressure solve treats as liquid. */
  classify() {
    const { sy, sz, type, solid, cut, cnt, wu, wv, ww, p, rowI0, rowI1, rowK0, rowK1 } = this;
    type.fill(AIR);
    for (let j = this.j0; j <= this.j1; j++) {
      const i0 = rowI0[j], i1 = rowI1[j];
      for (let k = rowK0[j]; k <= rowK1[j]; k++) {
        let c = i0 + j * sy + k * sz;
        for (let i = i0; i <= i1; i++, c++) {
          if (solid[c]) { type[c] = SOLID; continue; }
          let f = cnt[c] > 0;
          if (!f) {
            if (cut[c]) {
              // Slivers against the wall rarely hold a particle of their own; they
              // are wet whenever the liquid beside or above them is.
              f = (cnt[c - 1] > 0 && wu[c] > 0) || (cnt[c + 1] > 0 && wu[c + 1] > 0) ||
                  (cnt[c - sz] > 0 && ww[c] > 0) || (cnt[c + sz] > 0 && ww[c + sz] > 0) ||
                  (cnt[c + sy] > 0 && wv[c + sy] > 0);
            } else {
              // A lone empty cell under the surface is sampling noise, not a bubble.
              f = cnt[c + sy] > 0 && cnt[c - 1] > 0 && cnt[c + 1] > 0 && cnt[c - sz] > 0 && cnt[c + sz] > 0;
            }
          }
          if (f) type[c] = FLUID;
        }
      }
    }
    const list = this.fluidList;
    for (let n = 0; n < this.nFluid; n++) { const c = list[n]; if (type[c] !== FLUID) p[c] = 0; }
  }

  /** The dripper and the server lose warmth to the room, and the coffee in the server to both. */
  heatEquipment(dt: number): void {
    for (const b of this.bodies) {
      const q = this.hOut * b.area * (b.T - this.ambient) * dt;
      b.T -= q / b.C;
      this.heatToAir += q;
    }
    const s = this.server;
    if (s.mass > 1e-9) {
      const R = this.serverR, T = s.heat / (s.mass * this.cw), body = this.bodies[1];
      const depth = s.mass / (this.rho * Math.PI * R * R);
      const cap = s.mass * this.cw;
      // Never more in one step than would bring the two to the same temperature.
      let q = this.hWall * (Math.PI * R * R + 2 * Math.PI * R * depth) * (T - body.T) * dt;
      const even = (T - body.T) * cap * body.C / (cap + body.C);
      if (Math.abs(q) > Math.abs(even)) q = even;
      s.heat -= q; body.T += q / body.C;
      let a = this.hAir * Math.PI * R * R * (T - this.ambient) * dt;
      if (a > 0.5 * cap * (T - this.ambient)) a = 0.5 * cap * (T - this.ambient);
      s.heat -= a; this.heatToAir += a;
    }
  }

  /** Where the bed is this step, how open each of its cells is and how hard it is to flow through. */
  bedState(dt = 0): void {
    const { nx, ny, nz, sy, sz, bedList, bedMass, gMax, soaked, bedT, theta, bedCell, visc, por, ipor, wet, tip, slow, dens, satNorm, bub, gasV, vent } = this;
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
    const jTop = Math.min(ny - 2, this.jBedTop);
    for (let k = 1; k < nz - 1; k++) {
      for (let j = this.jLow; j <= jTop; j++) {
        let c = 1 + j * sy + k * sz;
        for (let i = 1; i < nx - 1; i++, c++) {
          const G = bedMass[c];
          if (!(G > 0)) continue;
          if (j > top) top = j;
          this.frothTop[i + k * sy] = c;
          const th = G / gMax[c], t1 = th < 1 ? th : 1;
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
          const kr = (1 - sg) * (1 - sg) * (1 - sg);
          visc[c] = waterViscosity(bedT[c]) * ref * a * a * a * b * b * (tip[c] ? clog : 1) / (kr * (1 + cp * crack[c]));
          crack[c] *= heal;
          if (th >= 0.5) {
            bedCell[c] = 1;
            const fill = dens[c] * satNorm[c] * (1 / 0.75);
            slow[c] = fill >= 1 || w < 0.5 ? 1 : fill > 0.25 ? 1 / (fill * fill * fill) : 64;
          }
          bedList[nBed++] = c;
        }
      }
    }
    this.nBed = nBed;
    if (dt > 0 && this.stirLeft > 0) this._stirBed(dt);
    if (dt > 0) this._knockBed(dt);
    if (dt > 0) this._popFroth(dt);
    this.jBedTop = top;
  }

  /** Grounds with nothing under them drop, and grounds standing steeper than 45° slip down to the side. */
  settleBed(dt: number): void {
    const { sy, sz, bedList, bedMass, gMax, conn, gasV, tip } = this;
    const k = this.g / 9.81;
    const fall = Math.min(1, this.groundsFall * k * dt * this.ih), slide = Math.min(1, this.groundsSlide * k * dt * this.ih);
    const rot = this.steps & 3;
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
        const c = bedList[n], over = bedMass[c] - cap(c), a = c + sy;
        // Grounds in the point of the paper are wedged there.
        if (over > 1e-6 * gMax[c] && !tip[c] && (conn[c] & 8) && gMax[a] > 0) this._moveGrounds(c, a, Math.min(over, gMax[c] * fall));
      }
    }
    for (let n = 0; n < this.nBed; n++) {
      const c = bedList[n], G = bedMass[c];
      if (!(G > 0)) continue;
      const d = c - sy;
      if ((conn[c] & 4) && cap(d) - bedMass[d] > 1e-6 * gMax[d]) {
        this._moveGrounds(c, d, Math.min(G, gMax[c] * fall, cap(d) - bedMass[d]));
        continue;
      }
      for (let t = 0; t < 4; t++) {
        const dir = (t + rot) & 3;
        const sd = c + (dir === 0 ? -1 : dir === 1 ? 1 : dir === 2 ? -sz : sz), e = sd - sy;
        const bit = dir === 0 ? 1 : dir === 1 ? 2 : dir === 2 ? 16 : 32;
        if (!(conn[c] & bit) || !(conn[sd] & 4) || bedMass[sd] >= 0.5 * gMax[sd]) continue;
        const room = cap(e) - bedMass[e];
        if (room > 1e-6 * gMax[e]) { this._moveGrounds(c, e, Math.min(G, gMax[c] * slide, room)); break; }
      }
    }
  }

  /** Wet grounds give off their CO₂ as bubbles in the pores of packed grounds (see sim.ts). */
  _degas(c: number, w: number, th: number, gasK: number, co2: number, gasArr: number, arrRef: number): void {
    const gas = this.gas, g = gas[c];
    if (!(g > 0 && w > 0)) return;
    const TK = this.bedT[c] + 273.15, f = w * Math.exp(gasArr * (arrRef - 1 / TK));
    // Weibull release of shape 1/2: g / g0 = exp(-L), with L² going up with the hot, wet time.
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
    const { bedMass, gMax, gasV } = this, up = this.sy;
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
    const up = this.sy, f = Math.min(1, this.gasRise * dt * this.ih), fd = Math.exp(-dt / this.ventTau);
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

  /** Stir the top stirDepth of the bed and the water over it with a spoon, for the given seconds. */
  stir(seconds = 3): void { this.stirLeft = Math.max(this.stirLeft, seconds); }

  /** Swirl the dripper round a swirlRadius circle at swirlRate, for the given seconds. */
  swirl(seconds = 3): void {
    if (!(this.swirlLeft > 0)) this.swirlOn = 0;
    this.swirlLeft = Math.max(this.swirlLeft, seconds);
  }

  /**
   * The spoon's reach in each column of the bed, from its top cell down stirDepth: clumps there
   * break up, cracks close and bubbles are let out through the top.
   */
  _stirBed(dt: number): void {
    const { frothTop, stirFloor, gMax, clump, crack, gasV, vent } = this, up = this.sy;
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
      stirFloor[a] = (((t % this.sz) / this.sy) | 0) - n + 1;
      if (v > 0) { this.gasVented += v; vent[t] += v; this._froth(t, v); }
    }
  }

  /** Where the pour ran fast over the bed, the bubbles in its top are let out (see sim.ts). */
  _knockBed(dt: number): void {
    const { frothTop, knock, gMax, gasV, vent } = this, up = this.sy;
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
      const a = ((px[p] * ih) | 0) + ((this.pz[p] * ih) | 0) * this.sy;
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
    const { froth, frothTop, type } = this, up = this.sy;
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
    if (v > 0 && this.gMax[c] > 0 && (this.type[c + this.sy] === FLUID || this._wetNow(c) >= 0.5)) this.froth[(c % this.sy) + ((c / this.sz) | 0) * this.sy] += v * this.bulkDensity * this.h / this.gMax[c];
  }

  /** How soaked cell c's grounds are, 0 to 1 (see sim.ts). */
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
    const j = ((b % this.sz) / this.sy) | 0;
    if (j > this.jBedTop) this.jBedTop = j;
  }

  /** Grounds come to rest in cell c; a cell that is already packed passes them up. */
  _deposit(c: number, g: number, a: number, s: number, T: number): void {
    const { sy, sz, bedMass, gMax, soaked, sol, bedT, cw, cCoffee } = this;
    let k = c;
    for (let t = 0; t < 8 && g > 0; t++) {
      const up = k + sy;
      const last = t === 7 || up >= this.N || !(gMax[up] > 0);
      const room = gMax[k] - bedMass[k];
      if (gMax[k] > 0 && (room > 0 || last)) {
        const x = last || g <= room ? 1 : room / g, m = g * x, w = a * x, so = s * x;
        const cb = bedMass[k] * cCoffee + soaked[k] * cw, ca = m * cCoffee + w * cw;
        bedT[k] = (cb * bedT[k] + ca * T) / (cb + ca);
        // Grounds settling out of the water are loose and fill in the cracks they land in.
        this.crack[k] *= bedMass[k] / (bedMass[k] + m);
        bedMass[k] += m; soaked[k] += w; sol[k] += so;
        g -= m; a -= w; s -= so;
        const j = ((k % sz) / sy) | 0;
        if (j > this.jBedTop) this.jBedTop = j;
      }
      if (last) break;
      k = up;
    }
    if (g > 0) { this.groundsLost += g; this.heatLost += (g * cCoffee + a * cw) * T; }
  }

  _erode(p: number, b: number, want: number): void {
    const { bedMass, soaked, sol, fines, bedT, pm, pg, pga, pgs, pf, pT, cw, cCoffee } = this;
    const G = bedMass[b];
    let m = Math.min(want, this.loadMax * pm[p] - pg[p]);
    if (!(m > 0)) return;
    if (m > G * (1 - 1e-6)) m = G;
    const x = m / G, w = x * soaked[b], so = x * sol[b], f = x * fines[b];
    const cp = pm[p] * cw + pg[p] * cCoffee + pga[p] * cw, ca = m * cCoffee + w * cw;
    pT[p] = (cp * pT[p] + ca * bedT[b]) / (cp + ca);
    this._gasOut(b, x * this.gas[b]);
    if (m === G) { bedMass[b] = 0; soaked[b] = 0; sol[b] = 0; fines[b] = 0; this.gas[b] = 0; this.bub[b] = 0; this.crack[b] = 0; this._ventAll(b); }
    else { bedMass[b] = G - m; soaked[b] -= w; sol[b] -= so; fines[b] -= f; this.gas[b] *= 1 - x; }
    pg[p] += m; pga[p] += w; pgs[p] += so; pf[p] += f / pm[p];
  }

  clogFactor(): number {
    return this.doseMass > 0 ? Math.min(8, 1 + this.clogGain * this.finesAtPaper / this.doseMass) : 1;
  }

  /** Gravity on the faces that carry liquid. */
  applyForces(dt: number): void {
    const { sy, sz, type, v, mv, rowI0, rowI1, rowK0, rowK1 } = this;
    const gdt = this.g * dt;
    for (let j = this.j0; j <= this.j1; j++) {
      const i0 = rowI0[j], i1 = rowI1[j];
      for (let k = rowK0[j]; k <= rowK1[j]; k++) {
        let c = i0 + j * sy + k * sz;
        for (let i = i0; i <= i1; i++, c++) {
          if (mv[c] > 0 || type[c] === FLUID || type[c - sy] === FLUID) v[c] -= gdt;
        }
      }
    }
    if (this.stirLeft > 0) this._stirFlow(dt);
    if (this.swirlLeft > 0) this._swirlFlow(dt);
  }

  /**
   * The swirl's pull on all the water, r ω² turning round with the hand, eased in and out
   * over half a second as a hand would.
   */
  _swirlFlow(dt: number): void {
    const { sy, sz, nx, nz, type, u, w, mu, mw } = this;
    const om = 2 * Math.PI * this.swirlRate;
    const ease = Math.min(1, this.swirlOn / 0.5, this.swirlLeft / 0.5);
    const a = this.swirlRadius * om * om * ease * dt;
    const ax = a * Math.cos(this.swirlAngle), az = a * Math.sin(this.swirlAngle);
    this.swirlAngle += om * dt; this.swirlOn += dt; this.swirlLeft -= dt;
    for (let k = 1; k < nz - 1; k++) for (let j = this.j0; j <= this.j1; j++) {
      let c = 1 + j * sy + k * sz;
      for (let i = 1; i < nx - 1; i++, c++) {
        if (mu[c] > 0 || type[c] === FLUID || type[c - 1] === FLUID) u[c] += ax;
        if (mw[c] > 0 || type[c] === FLUID || type[c - sz] === FLUID) w[c] += az;
      }
    }
  }

  /** The spoon drags the water in its reach round the axis at stirSpeed (solid-body within 1 cm of it). */
  _stirFlow(dt: number): void {
    const { sy, sz, nx, nz, h, u, w, mu, mw, stirFloor } = this;
    const f = 1 - Math.exp(-dt / this.stirTau), vS = this.stirSpeed, r0 = 0.01;
    for (let k = 1; k < nz - 1; k++) for (let i = 1; i < nx - 1; i++) {
      const fl = stirFloor[i + k * sy];
      if (fl < 0) continue;
      const xu = i * h - this.xoff, zu = (k + 0.5) * h - this.zoff, ru = Math.max(r0, Math.hypot(xu, zu));
      const xw = (i + 0.5) * h - this.xoff, zw = k * h - this.zoff, rw = Math.max(r0, Math.hypot(xw, zw));
      const ut = -vS * zu / ru, wt = vS * xw / rw;
      for (let j = Math.max(fl, this.j0), c = i + j * sy + k * sz; j <= this.j1; j++, c += sy) {
        if (mu[c] > 0) u[c] += (ut - u[c]) * f;
        if (mw[c] > 0) w[c] += (wt - w[c]) * f;
      }
    }
  }

  /**
   * Pressure projection with implicit Darcy drag: each face ends the step at
   * u = β (u* − Δp'), β = 1 / (1 + (ν/K) dt), p' = p dt / (ρ h), and the net
   * flux out of every liquid cell is zero.
   */
  project(dt: number): void {
    const { sy, sz, h, type, u, v, w, wu, wv, ww, au, av, aw, tu, tv, tw, visc, slow, p, dens, rowI0, rowI1, rowK0, rowK1, cidx } = this;
    const alpha = this.bedAlpha;
    const { d, ax, ay, az, axl, ayd, azb, r, z, s, q, x, pre, pl, pd, pb, pr, pu, pf, iL, iR, iD, iU, iB, iF } = this.sv;
    const list = this.fluidList;
    const j0 = this.j0, j1 = this.j1;

    for (let j = j0; j <= j1 + 1; j++) {
      const jj = j <= j1 ? j : j1;
      const i0 = rowI0[jj], i1 = rowI1[jj] + 1, k1 = rowK1[jj] + 1;
      for (let k = rowK0[jj]; k <= k1; k++) {
        let c = i0 + j * sy + k * sz;
        for (let i = i0; i <= i1; i++, c++) {
          const vc = visc[c], sc = slow[c];
          const su = slow[c - 1] < sc ? slow[c - 1] : sc, sv = slow[c - sy] < sc ? slow[c - sy] : sc, sw = slow[c - sz] < sc ? slow[c - sz] : sc;
          const bu = 1 / (1 + alpha * 0.5 * (visc[c - 1] + vc) * su * dt);
          const bv = 1 / (1 + alpha * 0.5 * (visc[c - sy] + vc) * sv * dt);
          const bw = 1 / (1 + alpha * 0.5 * (visc[c - sz] + vc) * sw * dt);
          tu[c] = bu; tv[c] = bv; tw[c] = bw;
          au[c] = wu[c] * bu; av[c] = wv[c] * bv; aw[c] = ww[c] * bw;
        }
      }
    }

    for (let n = 0; n < this.nFluid; n++) cidx[list[n]] = -1;
    let nf = 0;
    // Number them in memory order, so every cell's lower neighbours come before it.
    let kLo = this.nz, kHi = -1;
    for (let j = j0; j <= j1; j++) { if (rowK0[j] < kLo) kLo = rowK0[j]; if (rowK1[j] > kHi) kHi = rowK1[j]; }
    for (let k = kLo; k <= kHi; k++) {
      for (let j = j0; j <= j1; j++) {
        if (k < rowK0[j] || k > rowK1[j]) continue;
        const i0 = rowI0[j], i1 = rowI1[j];
        let c = i0 + j * sy + k * sz;
        for (let i = i0; i <= i1; i++, c++) if (type[c] === FLUID) { cidx[c] = nf; list[nf++] = c; }
      }
    }
    this.nFluid = nf;
    this.pcgIters = 0;

    const rescale = dt / this.lastDt;
    const hOverDt = h / dt;
    const { driftStart, driftK, sparseStart, sparseK, cut, bedCell, wet, capSelf, capList, pStamp } = this;
    const stamp = this.steps + 2;
    for (let a = 0; a < this.nCap; a++) capSelf[capList[a]] = 0;
    let nCap = 0;
    const capE = this.nBed > 0 ? this.capEntry * dt / (this.rho * h) : 0;
    const capD = Math.min(this.capDry, this.capEntry) * dt / (this.rho * h);
    // Where the surface is in the coffee bed, the menisci between the grounds set the
    // pressure on the air side (see sim.ts): pinned in wetted grounds, a weak pull in dry ones.
    const gh = this.g * dt;
    if (capE > 0) {
      const was = stamp - 1;
      for (let n = 0; n < nf; n++) {
        const c = list[n];
        if (!bedCell[c]) continue;
        if (type[c - 1] !== AIR && type[c + 1] !== AIR && type[c - sy] !== AIR && type[c + sy] !== AIR && type[c - sz] !== AIR && type[c + sz] !== AIR) continue;
        capSelf[c] = pStamp[c] === was ? p[c] * rescale
          : pStamp[c - sy] === was ? p[c - sy] * rescale - gh
            : pStamp[c + sy] === was ? p[c + sy] * rescale + gh
              : pStamp[c - 1] === was ? p[c - 1] * rescale
                : pStamp[c + 1] === was ? p[c + 1] * rescale
                  : pStamp[c - sz] === was ? p[c - sz] * rescale
                    : pStamp[c + sz] === was ? p[c + sz] * rescale : 0;
        capList[nCap++] = c;
      }
    }
    this.nCap = nCap;
    const ghost = capE > 0
      ? (l: number, a: number): number => {
        let g = 0;
        if (bedCell[l]) {
          const dz = a - l;
          g = capSelf[l] - (dz === sy ? gh : dz === -sy ? -gh : 0);
          if (g > 0) g = 0; else if (g < -capE) g = -capE;
        }
        if (bedCell[a]) { const ww2 = wet[a]; return -capD * (1 - ww2) + g * ww2; }
        return g;
      }
      : null;

    let bmax = 0;
    for (let n = 0; n < nf; n++) {
      const c = list[n];
      const cl = au[c], cr = au[c + 1], cb = av[c], ct = av[c + sy], ck = aw[c], cf = aw[c + sz];
      const diag = cl + cr + cb + ct + ck + cf;
      d[n] = diag;
      const nl = cidx[c - 1], nr = cidx[c + 1], nd = cidx[c - sy], nu = cidx[c + sy], nb = cidx[c - sz], nn = cidx[c + sz];
      iL[n] = nl < 0 ? nf : nl; iR[n] = nr < 0 ? nf : nr;
      iD[n] = nd < 0 ? nf : nd; iU[n] = nu < 0 ? nf : nu;
      iB[n] = nb < 0 ? nf : nb; iF[n] = nn < 0 ? nf : nn;
      ax[n] = nr < 0 ? 0 : -cr; ay[n] = nu < 0 ? 0 : -ct; az[n] = nn < 0 ? 0 : -cf;
      axl[n] = nl < 0 ? 0 : -cl; ayd[n] = nd < 0 ? 0 : -cb; azb[n] = nb < 0 ? 0 : -ck;
      let b = -(cr * u[c + 1] - cl * u[c] + ct * v[c + sy] - cb * v[c] + cf * w[c + sz] - ck * w[c]);
      if (ghost) {
        if (nl < 0 && cl > 0) b += cl * ghost(c, c - 1);
        if (nr < 0 && cr > 0) b += cr * ghost(c, c + 1);
        if (nd < 0 && cb > 0) b += cb * ghost(c, c - sy);
        if (nu < 0 && ct > 0) b += ct * ghost(c, c + sy);
        if (nb < 0 && ck > 0) b += ck * ghost(c, c - sz);
        if (nn < 0 && cf > 0) b += cf * ghost(c, c + sz);
      }
      // Keep the particle density honest so pools hold the volume that was poured.
      const ratio = dens[c];
      if (ratio > driftStart) {
        b += driftK * Math.min(ratio - driftStart, 0.5) * hOverDt * diag / 6;
      } else if (ratio < sparseStart && !cut[c] && nl >= 0 && nr >= 0 && nb >= 0 && nn >= 0 && nu >= 0 &&
                 type[c + 2 * sy] === FLUID && type[c - sy] !== AIR) {
        b -= sparseK * Math.min(sparseStart - ratio, 0.5) * hOverDt * diag / 6;
      }
      r[n] = b;
      const ab = b < 0 ? -b : b;
      if (ab > bmax) bmax = ab;
      x[n] = p[c] * rescale;
    }
    d[nf] = ax[nf] = ay[nf] = az[nf] = r[nf] = z[nf] = s[nf] = q[nf] = x[nf] = pre[nf] = 0;

    if (nf > 0 && bmax > 0 && this.K) {
      this.pcgIters = this.K.pcg(this._solver.byteOffset, nf, this.pcgMaxIter, Math.max(this.pcgAbsTol, this.pcgTol * bmax));
    } else if (nf > 0 && bmax > 0) {
      // MIC(0) preconditioner (Bridson, "Fluid Simulation for Computer Graphics").
      const tau = 0.97, sigma = 0.25;
      for (let n = 0; n < nf; n++) {
        const l = iL[n], dn = iD[n], bk = iB[n];
        const al = axl[n] * pre[l], ad = ayd[n] * pre[dn], ab = azb[n] * pre[bk];
        let e = d[n] - al * al - ad * ad - ab * ab
          - tau * (al * (ay[l] + az[l]) * pre[l] + ad * (ax[dn] + az[dn]) * pre[dn] + ab * (ax[bk] + ay[bk]) * pre[bk]);
        if (e < sigma * d[n]) e = d[n];
        const pi = 1 / Math.sqrt(e);
        pre[n] = pi;
        pl[n] = al; pd[n] = ad; pb[n] = ab;
        pr[n] = ax[n] * pi; pu[n] = ay[n] * pi; pf[n] = az[n] * pi;
      }
      const tol = Math.max(this.pcgAbsTol, this.pcgTol * bmax);
      let rmax = 0;
      for (let n = 0; n < nf; n++) {
        const a = d[n] * x[n] + ax[n] * x[iR[n]] + axl[n] * x[iL[n]] + ay[n] * x[iU[n]] + ayd[n] * x[iD[n]] + az[n] * x[iF[n]] + azb[n] * x[iB[n]];
        const res = r[n] - a;
        r[n] = res;
        const m = res < 0 ? -res : res;
        if (m > rmax) rmax = m;
      }
      if (rmax > tol) {
        let sigmaN = this._precondition(nf);
        for (let n = 0; n < nf; n++) s[n] = z[n];
        let it = 0;
        for (; it < this.pcgMaxIter; it++) {
          let sAs = 0;
          for (let n = 0; n < nf; n++) {
            const sn = s[n];
            const a = d[n] * sn + ax[n] * s[iR[n]] + axl[n] * s[iL[n]] + ay[n] * s[iU[n]] + ayd[n] * s[iD[n]] + az[n] * s[iF[n]] + azb[n] * s[iB[n]];
            z[n] = a;
            sAs += a * sn;
          }
          if (!(sAs > 0)) break;
          const al = sigmaN / sAs;
          rmax = 0;
          for (let n = 0; n < nf; n++) {
            x[n] += al * s[n];
            const res = r[n] - al * z[n];
            r[n] = res;
            const m = res < 0 ? -res : res;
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

    // Velocity update; faces closed by solids are refilled by extrapolation.
    const { mu, mv, mw, validU, validV, validW } = this;
    validU.fill(0); validV.fill(0); validW.fill(0);
    for (let j = j0; j <= j1; j++) {
      const i0 = rowI0[j], i1 = rowI1[j] + 1, k1 = rowK1[j] + 1;
      for (let k = rowK0[j]; k <= k1; k++) {
        let c = i0 + j * sy + k * sz;
        for (let i = i0; i <= i1; i++, c++) {
          const wetC = type[c] === FLUID;
          if (wu[c] > 0) {
            const n2 = c - 1, wetN = type[n2] === FLUID;
            if (wetC || wetN) {
              const hi = wetC ? p[c] : ghost ? ghost(n2, c) : 0, lo = wetN ? p[n2] : ghost ? ghost(c, n2) : 0;
              u[c] = tu[c] * (u[c] - (hi - lo)); validU[c] = 1;
            } else if (mu[c] > 0) { u[c] *= tu[c]; validU[c] = 1; }
          }
          if (wv[c] > 0) {
            const n2 = c - sy, wetN = type[n2] === FLUID;
            if (wetC || wetN) {
              const hi = wetC ? p[c] : ghost ? ghost(n2, c) : 0, lo = wetN ? p[n2] : ghost ? ghost(c, n2) : 0;
              v[c] = tv[c] * (v[c] - (hi - lo)); validV[c] = 1;
            } else if (mv[c] > 0) { v[c] *= tv[c]; validV[c] = 1; }
          }
          if (ww[c] > 0) {
            const n2 = c - sz, wetN = type[n2] === FLUID;
            if (wetC || wetN) {
              const hi = wetC ? p[c] : ghost ? ghost(n2, c) : 0, lo = wetN ? p[n2] : ghost ? ghost(c, n2) : 0;
              w[c] = tw[c] * (w[c] - (hi - lo)); validW[c] = 1;
            } else if (mw[c] > 0) { w[c] *= tw[c]; validW[c] = 1; }
          }
        }
      }
    }
  }

  /** z = M⁻¹ r for the MIC(0) factor; returns z·r. */
  _precondition(nf: number): number {
    const { r, z, q, pre, pl, pd, pb, pr, pu, pf, iL, iR, iD, iU, iB, iF } = this.sv;
    q[nf] = 0; z[nf] = 0;
    for (let n = 0; n < nf; n++) q[n] = (r[n] - pl[n] * q[iL[n]] - pd[n] * q[iD[n]] - pb[n] * q[iB[n]]) * pre[n];
    let dot = 0;
    for (let n = nf - 1; n >= 0; n--) {
      const t = (q[n] - pr[n] * z[iR[n]] - pu[n] * z[iU[n]] - pf[n] * z[iF[n]]) * pre[n];
      z[n] = t;
      dot += t * r[n];
    }
    return dot;
  }

  /** Carry face velocities two cells past the liquid so particles near the surface can sample them. */
  extrapolate(a: Float64Array, valid: Uint8Array): void {
    const { sy, sz, rowI0, rowI1, rowK0, rowK1, j0, j1 } = this;
    if (this.K) {
      this.K.extrapolate(a.byteOffset, valid.byteOffset, sy, sz, rowI0.byteOffset, rowI1.byteOffset, rowK0.byteOffset, rowK1.byteOffset, j0, j1);
      return;
    }
    for (let L = 1; L <= 2; L++) {
      for (let j = j0; j <= j1; j++) {
        const i0 = rowI0[j], i1 = rowI1[j] + 1, k1 = rowK1[j] + 1;
        for (let k = rowK0[j]; k <= k1; k++) {
          let c = i0 + j * sy + k * sz;
          for (let i = i0; i <= i1; i++, c++) {
            if (valid[c]) continue;
            let sum = 0, n = 0, m;
            m = valid[c - 1]; if (m && m <= L) { sum += a[c - 1]; n++; }
            m = valid[c + 1]; if (m && m <= L) { sum += a[c + 1]; n++; }
            m = valid[c - sy]; if (m && m <= L) { sum += a[c - sy]; n++; }
            m = valid[c + sy]; if (m && m <= L) { sum += a[c + sy]; n++; }
            m = valid[c - sz]; if (m && m <= L) { sum += a[c - sz]; n++; }
            m = valid[c + sz]; if (m && m <= L) { sum += a[c + sz]; n++; }
            if (n) { a[c] = sum / n; valid[c] = L + 1; }
          }
        }
      }
    }
    for (let j = j0; j <= j1; j++) {
      const i0 = rowI0[j], i1 = rowI1[j] + 1, k1 = rowK1[j] + 1;
      for (let k = rowK0[j]; k <= k1; k++) {
        let c = i0 + j * sy + k * sz;
        for (let i = i0; i <= i1; i++, c++) if (!valid[c]) a[c] = 0;
      }
    }
  }

  /** APIC transfer back: velocity and its gradient at each particle. */
  gridToParticles() {
    const { ih, n, px, py, pz, pvx, pvy, pvz, C, u, v, w, ipor, sy, sz } = this;
    if (this.K) {
      this.vmax = Math.sqrt(this.K.g2p(n, ih, sy, sz, px.byteOffset, py.byteOffset, pz.byteOffset, pvx.byteOffset, pvy.byteOffset, pvz.byteOffset,
        C.byteOffset, u.byteOffset, v.byteOffset, w.byteOffset, ipor.byteOffset));
      return;
    }
    let vmax2 = 0;
    for (let p = 0; p < n; p++) {
      const gx = px[p] * ih, gy = py[p] * ih, gz = pz[p] * ih;
      const ci = gx | 0, cj = gy | 0, ck = gz | 0;
      const fx = gx - 0.5, fy = gy - 0.5, fz = gz - 0.5;
      const i1 = fx | 0, j1 = fy | 0, k1 = fz | 0, tx1 = fx - i1, ty1 = fy - j1, tz1 = fz - k1;
      const tx0 = gx - ci, ty0 = gy - cj, tz0 = gz - ck;
      const o = 9 * p;
      const vx = gather(u, ci + j1 * sy + k1 * sz, sy, sz, tx0, ty1, tz1);
      C[o] = GX * ih; C[o + 1] = GY * ih; C[o + 2] = GZ * ih;
      const vy = gather(v, i1 + cj * sy + k1 * sz, sy, sz, tx1, ty0, tz1);
      C[o + 3] = GX * ih; C[o + 4] = GY * ih; C[o + 5] = GZ * ih;
      const vz = gather(w, i1 + j1 * sy + ck * sz, sy, sz, tx1, ty1, tz0);
      C[o + 6] = GX * ih; C[o + 7] = GY * ih; C[o + 8] = GZ * ih;
      pvx[p] = vx; pvy[p] = vy; pvz[p] = vz;
      const ip = ipor[ci + cj * sy + ck * sz];
      const s2 = (vx * vx + vy * vy + vz * vz) * ip * ip;
      if (s2 > vmax2) vmax2 = s2;
    }
    this.vmax = Math.sqrt(vmax2);
  }

  /** Push a particle out of the wall along the distance gradient; kill inward velocity. */
  collide(p: number): void {
    const { ih, phi, px, py, pz, pvx, pvy, pvz, sy, sz } = this;
    const gx = px[p] * ih, gy = py[p] * ih, gz = pz[p] * ih;
    const i = gx | 0, j = gy | 0, k = gz | 0;
    if (gather(phi, i + j * sy + k * sz, sy, sz, gx - i, gy - j, gz - k) >= this.rc) return;
    const x = this.ox + px[p], y = this.oy + py[p], z = this.oz + pz[p];
    const f = this.sdf(x, y, z);
    if (f >= this.rc) return;
    const e = 0.25 * this.h;
    let nx = this.sdf(x + e, y, z) - this.sdf(x - e, y, z);
    let ny = this.sdf(x, y + e, z) - this.sdf(x, y - e, z);
    let nz = this.sdf(x, y, z + e) - this.sdf(x, y, z - e);
    const len = Math.sqrt(nx * nx + ny * ny + nz * nz);
    if (len < 1e-12) return;
    nx /= len; ny /= len; nz /= len;
    const push = this.rc - f;
    px[p] += nx * push; py[p] += ny * push; pz[p] += nz * push;
    const vn = pvx[p] * nx + pvy[p] * ny + pvz[p] * nz;
    if (vn < 0) { pvx[p] -= vn * nx; pvy[p] -= vn * ny; pvz[p] -= vn * nz; }
  }

  /** Water that has left the scene: through the paper it falls to the server, otherwise it is spilled. */
  _leave(p: number, below: boolean): void {
    const { pc, pm, pT, pf, pg, pga, cw, cCoffee } = this;
    const x = this.ox + this.px[p], z = this.oz + this.pz[p];
    const r = Math.sqrt((x - this.x0) * (x - this.x0) + z * z);
    this.groundsLost += pg[p]; this.soluteLost += this.pgs[p]; // the grounds it carries, with their solubles
    this.heatLost += (pg[p] * cCoffee + pga[p] * cw) * pT[p];
    this.finesLost += pf[p] * pm[p];
    if (below && r < this.scene.cone.rLip + 2e-3 && this.nDrips < this.maxDrips) {
      const d = this.nDrips++;
      this.dx[d] = x; this.dy[d] = this.oy + this.py[p]; this.dz[d] = z;
      this.dvy[d] = this.pvy[p]; this.dm[d] = pm[p]; this.dc[d] = pc[p]; this.dT[d] = pT[p];
    } else {
      this.soluteLost += pc[p] * pm[p];
      this.lostMass += pm[p];
      this.heatLost += pm[p] * cw * pT[p];
    }
    this.removeParticle(p);
  }

  /** Drops fall freely from the paper and join the pool in the server. */
  moveDrips(dt: number): void {
    const { dx, dy, dz, dvy, dm, dc, dT, server, cw } = this;
    const level = this.serverLevel(), gdt = this.g * dt;
    for (let d = this.nDrips - 1; d >= 0; d--) {
      dvy[d] -= gdt;
      dy[d] += dvy[d] * dt;
      if (dy[d] > level) continue;
      server.mass += dm[d]; server.solute += dc[d] * dm[d]; server.heat += dm[d] * cw * dT[d];
      const l = --this.nDrips;
      if (d !== l) { dx[d] = dx[l]; dy[d] = dy[l]; dz[d] = dz[l]; dvy[d] = dvy[l]; dm[d] = dm[l]; dc[d] = dc[l]; dT[d] = dT[l]; }
    }
  }

  /** Move particles, keep them out of the wall, and run the brewing chemistry and the traffic in grounds. */
  advect(dt: number): void {
    const { h, ih, px, py, pz, pvx, pvy, pvz, pc, pm, pT, bedCell, sol, wet, g, sy, sz } = this;
    const { type, cut, bedT, bedMass, bodies, cw, cCoffee, ambient } = this;
    const { pf, pg, pga, pgs, por, ipor, fines, soaked, gMax, theta, tip, cnt, bufG, bufA, bufS, bufH, bufM, bufList, bub } = this;
    const fWall = this.hWall / (this.rho * cw * h) * dt, fAir = this.hAir / (this.rho * cw * h) * dt;
    const fBed = 1 - Math.exp(-dt / this.tauBed);
    const arrK = this.extractEa / 8.314, arrRef = 1 / (this.refTemp + 273.15);
    const lo = 1.5 * h, hiX = this.nx * h - 1.5 * h, hiY = this.ny * h - 1.5 * h, hiZ = this.nz * h - 1.5 * h;
    const maxMove = 0.6 * h;
    const fAbs = 1 - Math.exp(-dt / this.absorbTau);
    const fAbsClump = 1 - Math.exp(-dt / (this.absorbTau * (1 + this.clumpSlow))), clump = this.clump;
    const kEx = this.kEx * this.grind * dt, kSurf = this.kSurf * dt, cSat = this.cSat;
    const ar = this.absorbRatio, yieldMax = this.maxYield, mT = this.targetMass();
    const kPick = this.finesPickup * dt, iSpeed = 1 / this.finesSpeed, kPore = this.bulkDensity / this.rho, bedFloor = this.bedFloor;
    const vCrit = this.erodeSpeed, kErode = this.erosion * kPore * dt * ih;
    // Bubbles leaving the bed rise through the water at bubbleRise and stir up the grounds in
    // their wakes. The share of the water they stir goes with the gas flux out of the cell below.
    const vent = this.vent, vBub = this.bubbleRise, kVent = this.ventStir * this.bulkDensity * h / (this.ventTau * this.bubbleRise);
    const kBub = vBub > vCrit ? kErode * (vBub - vCrit) : 0;
    // In the spoon's reach the water moves at least as fast as the spoon, as far as lifting the grounds is concerned.
    const stirring = this.stirLeft > 0, vS = this.stirSpeed, sFloor = this.stirFloor, knock = this.knock;
    const fSettle = Math.min(1, this.groundsSettle * (g / 9.81) * dt * ih), pack = 0.9;
    const body = bodies[0];
    let nBuf = 0;
    // The moves come first; porosity does not change in this loop, so the order makes no difference.
    const K = this.K, pv0 = this.pv0, pip = this.pip;
    if (K) {
      K.advect_move(this._wall.byteOffset, this.n, dt, maxMove, sy, sz, lo, hiX, hiY, hiZ, this.phi.byteOffset, ipor.byteOffset,
        px.byteOffset, py.byteOffset, pz.byteOffset, pvx.byteOffset, pvy.byteOffset, pvz.byteOffset, pv0.byteOffset, pip.byteOffset);
    }
    for (let p = this.n - 1; p >= 0; p--) {
      let vmag, speed;
      if (K) { vmag = pv0[p]; speed = vmag * pip[p]; } else {
      const ip = ipor[((px[p] * ih) | 0) + ((py[p] * ih) | 0) * sy + ((pz[p] * ih) | 0) * sz];
      const vx = pvx[p], vy = pvy[p], vz = pvz[p];
      vmag = Math.sqrt(vx * vx + vy * vy + vz * vz);
      speed = vmag * ip;
      const dist = speed * dt;
      if (dist > maxMove) {
        const ns = Math.min(8, Math.ceil(dist / maxMove));
        const sdt = dt / ns * ip;
        for (let k = 0; k < ns; k++) {
          px[p] += pvx[p] * sdt; py[p] += pvy[p] * sdt; pz[p] += pvz[p] * sdt;
          if (!(px[p] > lo && px[p] < hiX && py[p] > lo && py[p] < hiY && pz[p] > lo && pz[p] < hiZ)) break;
          this.collide(p);
        }
      } else {
        px[p] += vx * ip * dt; py[p] += vy * ip * dt; pz[p] += vz * ip * dt;
      }
      }
      let sp = speed, stirred = false;
      if (stirring) {
        const f = sFloor[((px[p] * ih) | 0) + ((pz[p] * ih) | 0) * sy];
        if (f >= 0 && ((py[p] * ih) | 0) >= f) { stirred = true; if (sp < vS) sp = vS; }
      }
      const x = px[p], y = py[p], z = pz[p];
      if (!(x > lo && x < hiX && y > lo && y < hiY && z > lo && z < hiZ)) { this._leave(p, !(y > lo)); continue; }
      const ci = (x * ih) | 0, cj = (y * ih) | 0, ck = (z * ih) | 0, c = ci + cj * sy + ck * sz;
      // Water that has left the bottom of the bed has gone through the paper; the fines
      // it carried stay behind, and so does anything bigger.
      if (y < bedFloor && !bedCell[c]) {
        if (pf[p] > 0) { this.finesAtPaper += pf[p] * pm[p]; pf[p] = 0; }
        if (pg[p] > 0) {
          // ...on the nearest part of the paper: its opening is the middle column.
          let k = ci + this.jLow * sy + ck * sz;
          if (!(gMax[k] > 0)) k = this.cAxis + this.jLow * sy;
          this._deposit(k, pg[p], pga[p], pgs[p], pT[p]); pg[p] = 0; pga[p] = 0; pgs[p] = 0;
        }
      }
      let cp = pm[p] * cw + pg[p] * cCoffee + pga[p] * cw;
      if (cut[c]) {
        const dT = fWall * (pT[p] - body.T);
        pT[p] -= dT; body.T += dT * cp / body.C;
      }
      const open = +(type[c - 1] === AIR) + +(type[c + 1] === AIR) + +(type[c - sy] === AIR) + +(type[c + sy] === AIR) + +(type[c - sz] === AIR) + +(type[c + sz] === AIR);
      if (open) {
        const dT = Math.min(0.5, fAir * open) * (pT[p] - ambient);
        pT[p] -= dT; this.heatToAir += dT * cp;
      }
      const G = bedMass[c];
      const kT = (G > 0 || pg[p] > 0) && pc[p] < cSat ? kEx * Math.exp(arrK * (arrRef - 1 / (pT[p] + 273.15))) : 0;
      if (G > 0) {
        const cap = ar * G - soaked[c];
        if (cap > 0) {
          // Dry grounds soak water up; whatever it had dissolved stays with it. Bubbles keep some of it off.
          let dm = pm[p] * (clump[c] ? fAbsClump : fAbs) * (1 - bub[c]);
          if (!clump[c] && pm[p] - dm < 0.1 * mT) dm = pm[p];
          if (dm > cap) dm = cap;
          sol[c] += pc[p] * dm;
          fines[c] += pf[p] * dm;
          this.absorbedMass += dm;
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
          const cb = G * cCoffee + soaked[c] * cw;
          const q = fBed * (pT[p] - bedT[c]) * cp * cb / (cp + cb);
          pT[p] -= q / cp; bedT[c] += q / cb;
        }
        if (kT > 0) {
          const mW = pm[p], th = theta[c];
          let dm = kT * (sol[c] / (yieldMax * G)) * (cSat - pc[p]) * mW * (th < 1 ? th : 1) * (1 - bub[c]) * wet[c];
          if (dm > sol[c]) dm = sol[c];
          sol[c] -= dm; pc[p] += dm / mW;
        }
        const fc = fines[c];
        if (fc > 0) {
          let dm = pm[p] * fc / (por[c] * gMax[c]) * kPore * kPick * speed * (1 + speed * iSpeed);
          if (dm > fc) dm = fc;
          fines[c] = fc - dm; pf[p] += dm / pm[p];
        }
        // Grounds at the face of the bed go with fast water; those inside it are held by their neighbours.
        if (sp > vCrit && kErode > 0 && !tip[c] &&
            (theta[c] < 0.5 || (gMax[c + sy] > 0 && theta[c + sy] < 0.5) ||
             (gMax[c - 1] > 0 && theta[c - 1] < 0.5) || (gMax[c + 1] > 0 && theta[c + 1] < 0.5) ||
             (gMax[c - sz] > 0 && theta[c - sz] < 0.5) || (gMax[c + sz] > 0 && theta[c + sz] < 0.5))) {
          this._erode(p, c, kErode * (sp - vCrit) * pm[p]);
        }
      } else {
        let b = c - sy;
        if (bedMass[b] > 0) { const a = (b % sy) + ((b / sz) | 0) * sy; if (speed > knock[a]) knock[a] = speed; }
        if (sp > vCrit && kErode > 0 && bedMass[b] > 0 && !tip[b]) this._erode(p, b, kErode * (sp - vCrit) * pm[p]);
        if (kBub > 0 && vent[b] > 0 && bedMass[b] > 0 && !tip[b]) {
          // Gas flux = vent / ventTau over the cell's top face, gMax / (bulkDensity h).
          const stir = vent[b] * kVent / gMax[b];
          const g0 = bedMass[b];
          this._erode(p, b, kBub * (stir < 1 ? stir : 1) * pm[p]);
          this.groundsByGas += g0 - bedMass[b];
        }
        if (!bedCell[b]) b -= sy;
        if (b >= 0 && bedCell[b] && pc[p] < cSat) {
          const mW = pm[p];
          const agit = stirred ? 1 : Math.min(1, vmag * 8);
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
          if (calm) { this._deposit(c, L, pga[p], pgs[p], pT[p]); pg[p] = 0; pga[p] = 0; pgs[p] = 0; }
        } else if (fSettle > 0) {
          const f = L < 1e-6 * pm[p] ? 1 : fSettle;
          const dg = L * f, da = pga[p] * f, ds = pgs[p] * f, d = c - sy;
          if (!(gMax[d] > 0) || theta[d] >= pack) {
            if (!calm || !(gMax[c] > 0)) continue;
            this._deposit(c, dg, da, ds, pT[p]);
          } else if (cnt[d] === 0) {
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
        const c = ((px[p] * ih) | 0) + ((py[p] * ih) | 0) * sy + ((pz[p] * ih) | 0) * sz;
        if (bufG[c] > 0) bufM[c] += pm[p];
      }
      for (let p = 0; p < n; p++) {
        const c = ((px[p] * ih) | 0) + ((py[p] * ih) | 0) * sy + ((pz[p] * ih) | 0) * sz;
        if (!(bufG[c] > 0)) continue;
        const sh = pm[p] / bufM[c], dg = sh * bufG[c], da = sh * bufA[c];
        const cp = pm[p] * cw + pg[p] * cCoffee + pga[p] * cw, ca = dg * cCoffee + da * cw;
        pT[p] = (cp * pT[p] + sh * bufH[c]) / (cp + ca);
        pg[p] += dg; pga[p] += da; pgs[p] += sh * bufS[c];
      }
      for (let k = 0; k < nBuf; k++) {
        const c = bufList[k];
        if (!(bufM[c] > 0)) this._deposit(c + sy, bufG[c], bufA[c], bufS[c], bufH[c] / (bufG[c] * cCoffee + bufA[c] * cw));
        bufG[c] = 0; bufA[c] = 0; bufS[c] = 0; bufH[c] = 0; bufM[c] = 0;
      }
    }
  }

  /**
   * Keep the particles evenly spread: reorder them by cell, merge crumbs and
   * crowds, split particles that stand for too much room (water entering the
   * bed, where it only has the pores), and relax overlapping pairs apart.
   */
  separate() {
    const { ih, h, cellStart, sorted, pcell, rho, sy, sz, N } = this;
    const n = this.n;
    this._collideAll(false);
    if (this.K) {
      // Swapped by name, so `this` is read as a record of the arrays involved.
      const self = this as unknown as Record<SwapKey, ArrayView>;
      const K = this.K, B = this._back as Partial<Record<SwapKey, ArrayView>>;
      K.sort_cells(n, ih, sy, sz, N, this.px.byteOffset, this.py.byteOffset, this.pz.byteOffset, pcell.byteOffset, cellStart.byteOffset, sorted.byteOffset);
      for (const key of [...PERMUTED, 'C', 'pcell'] as const) {
        const src = self[key], dst = B[key]!;
        if (src.BYTES_PER_ELEMENT === 8) K.permute64(n, sorted.byteOffset, src.byteOffset, dst.byteOffset);
        else K.permute32(n, key === 'C' ? 9 : 1, sorted.byteOffset, src.byteOffset, dst.byteOffset);
        self[key] = dst; B[key] = src;
      }
    } else {
      const { px, py, pz } = this;
      cellStart.fill(0);
      for (let p = 0; p < n; p++) {
        const c = ((px[p] * ih) | 0) + ((py[p] * ih) | 0) * sy + ((pz[p] * ih) | 0) * sz;
        pcell[p] = c;
        cellStart[c]++;
      }
      let acc = 0;
      for (let c = 0; c < N; c++) { acc += cellStart[c]; cellStart[c] = acc; }
      cellStart[N] = acc;
      for (let p = 0; p < n; p++) sorted[--cellStart[pcell[p]]] = p;
      const B = this._back || (this._back = {});
      const self = this as unknown as Record<SwapKey, ArrayView>, back = B as Partial<Record<SwapKey, ArrayView>>;
      for (const key of PERMUTED) {
        const src = self[key];
        const dst = back[key] || (back[key] = blankLike(src, src.length));
        for (let a = 0; a < n; a++) dst[a] = src[sorted[a]];
        self[key] = dst; back[key] = src;
      }
      {
        const src = this.C, dst = B.C || (B.C = new Float32Array(src.length));
        for (let a = 0; a < n; a++) { const o = 9 * a, q = 9 * sorted[a]; for (let t = 0; t < 9; t++) dst[o + t] = src[q + t]; }
        this.C = dst; B.C = src;
      }
      const cdst = B.pcell || (B.pcell = new Int32Array(pcell.length));
      for (let a = 0; a < n; a++) cdst[a] = pcell[sorted[a]];
      this.pcell = cdst; B.pcell = pcell;
    }
    const { px, py, pz, pvx, pvy, pvz, C, pc, pf, pg, pga, pgs, pm, pT, ps, por, cw, cCoffee } = this;
    const cell = this.pcell;
    const mBase = this.targetMass();

    // Merge: a cell's lightest particle joins its nearest neighbour while the cell is over-full or it is a crumb.
    const maxPer = this.maxPerCell;
    for (let a = 0; a < n;) {
      const c = cell[a], b = cellStart[c + 1];
      if (b - a > 1) {
        const mT = mBase * por[c];
        let alive = b - a;
        while (alive > 1) {
          let l = -1, ml = Infinity;
          for (let q = a; q < b; q++) { const m = pm[q]; if (m > 0 && m < ml) { ml = m; l = q; } }
          if (!(alive > maxPer || ml < 0.25 * mT)) break;
          let k = -1, best = Infinity;
          for (let q = a; q < b; q++) {
            if (q === l || !(pm[q] > 0) || ml + pm[q] > 1.3 * mT) continue;
            const dx = px[q] - px[l], dy = py[q] - py[l], dz = pz[q] - pz[l], d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best) { best = d2; k = q; }
          }
          if (k < 0) break;
          const mk = pm[k], m = mk + ml, wk = mk / m, wl = ml / m;
          px[k] = wk * px[k] + wl * px[l]; py[k] = wk * py[k] + wl * py[l]; pz[k] = wk * pz[k] + wl * pz[l];
          pvx[k] = wk * pvx[k] + wl * pvx[l]; pvy[k] = wk * pvy[k] + wl * pvy[l]; pvz[k] = wk * pvz[k] + wl * pvz[l];
          const ok = 9 * k, ol = 9 * l;
          for (let t = 0; t < 9; t++) C[ok + t] = wk * C[ok + t] + wl * C[ol + t];
          pc[k] = wk * pc[k] + wl * pc[l];
          pf[k] = wk * pf[k] + wl * pf[l];
          if (pg[k] > 0 || pg[l] > 0) {
            const ck = mk * cw + pg[k] * cCoffee + pga[k] * cw, cl = ml * cw + pg[l] * cCoffee + pga[l] * cw;
            pT[k] = (ck * pT[k] + cl * pT[l]) / (ck + cl);
            pg[k] += pg[l]; pga[k] += pga[l]; pgs[k] += pgs[l];
            pg[l] = 0; pga[l] = 0; pgs[l] = 0;
          } else pT[k] = wk * pT[k] + wl * pT[l];
          pm[k] = m;
          pm[l] = 0; px[l] = NaN;
          alive--;
        }
      }
      a = b;
    }

    // Split, and work out the spacing each particle keeps.
    const sMax = 0.75 * h, rand = this.rand;
    for (let p = 0; p < n; p++) {
      let m = pm[p];
      if (!(m > 0)) { ps[p] = 0; continue; }
      const open = por[cell[p]];
      const mT = mBase * open;
      if (m > (open < 1 ? 1.5 : 2) * mT && this.n < this.maxP) {
        const half = 0.5 * m;
        const side = Math.min(sMax, Math.cbrt(half / (rho * open)));
        const ox = (rand() - 0.5) * side, oy = (rand() - 0.5) * side, oz = (rand() - 0.5) * side;
        const q = this.addParticle(px[p] + ox, py[p] + oy, pz[p] + oz, pvx[p], pvy[p], pvz[p], pc[p], half);
        const oq = 9 * q, op = 9 * p;
        for (let t = 0; t < 9; t++) C[oq + t] = C[op + t];
        pT[q] = pT[p]; pf[q] = pf[p];
        if (pg[p] > 0) { pg[q] = pg[p] *= 0.5; pga[q] = pga[p] *= 0.5; pgs[q] = pgs[p] *= 0.5; }
        px[p] -= ox; py[p] -= oy; pz[p] -= oz;
        pm[p] = m = half;
      }
      const side = Math.cbrt(m / (rho * open));
      ps[p] = 0.5 * (side < sMax ? side : sMax);
    }

    const kMix = this.kMix, kMixT = this.kMixT;
    // Each pair is met once: the rest of the particle's own cell, then the 13 cells "ahead" of it.
    const ahead = this._ahead || (this._ahead = [1, sy - 1, sy, sy + 1, sz - sy - 1, sz - sy, sz - sy + 1, sz - 1, sz, sz + 1, sz + sy - 1, sz + sy, sz + sy + 1]);
    if (this.K) {
      this.K.relax(n, sy, sz, cell.byteOffset, cellStart.byteOffset, px.byteOffset, py.byteOffset, pz.byteOffset, pm.byteOffset, ps.byteOffset,
        pc.byteOffset, pf.byteOffset, pT.byteOffset, pg.byteOffset, pga.byteOffset, kMix, kMixT, cw, cCoffee);
    } else for (let p = 0; p < n; p++) {
      const mp = pm[p];
      if (!(mp > 0)) continue;
      const c = cell[p], sp = ps[p];
      let x = px[p], y = py[p], z = pz[p];
      for (let t = 0; t < 14; t++) {
        let m, end;
        if (t === 0) { m = p + 1; end = cellStart[c + 1]; }
        else { const cc = c + ahead[t - 1]; m = cellStart[cc]; end = cellStart[cc + 1]; }
        for (; m < end; m++) {
          const dx = px[m] - x, dy = py[m] - y, dz = pz[m] - z;
          const d2 = dx * dx + dy * dy + dz * dz;
          const dm = sp + ps[m];
          if (!(d2 < dm * dm) || d2 === 0) continue;
          const d = Math.sqrt(d2);
          const mm = pm[m], inv = 1 / (mp + mm);
          const sft = (dm - d) / d;
          const fp = sft * mm * inv, fm = sft * mp * inv;
          x -= dx * fp; y -= dy * fp; z -= dz * fp;
          px[m] += dx * fm; py[m] += dy * fm; pz[m] += dz * fm;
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
      px[p] = x; py[p] = y; pz[p] = z;
    }
    for (let p = this.n - 1; p >= 0; p--) if (!(pm[p] > 0)) this.removeParticle(p);
    // Relaxing must not carry anything out of the grid.
    this._collideAll(true);
  }

  /** Pressure in pascals at a cell (the solve itself works in velocity units). */
  pressurePa(c: number): number { return this.p[c] * this.rho * this.h / this.lastDt; }

  /** Mass balance and brew metrics. Masses in grams. */
  stats(): Stats3D {
    let frothMax = 0;
    for (let a = 0; a < this.froth.length; a++) if (this.froth[a] > frothMax) frothMax = this.froth[a];
    const { n, px, py, pz, pc, pm, pT, cw, ih, sy, sz, bedCell, pg, pga, cCoffee, server } = this;
    let md = 0, mb = 0, sd = 0, td = 0, heatWater = 0, dust = 0, afloat = 0;
    for (let p = 0; p < n; p++) {
      const m = pm[p];
      heatWater += (m * cw + pg[p] * cCoffee + pga[p] * cw) * pT[p];
      dust += m * this.pf[p];
      afloat += pg[p];
      if (bedCell[((px[p] * ih) | 0) + ((py[p] * ih) | 0) * sy + ((pz[p] * ih) | 0) * sz]) mb += m;
      md += m; sd += pc[p] * m; td += pT[p] * m;
    }
    // Drops in the air count as already in the server.
    let ms = server.mass, ss = server.solute, hs = server.heat;
    for (let d = 0; d < this.nDrips; d++) { ms += this.dm[d]; ss += this.dc[d] * this.dm[d]; hs += this.dm[d] * cw * this.dT[d]; }
    let crackM = 0, dryM = 0, bedC = 0, heatBed = 0, loose = 0, loose0 = 0, resting = 0, gasLeft = 0, bubbles = 0;
    for (let c = 0; c < this.N; c++) {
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
      inDripper: md * 1000,
      inBed: mb * 1000,
      inServer: ms * 1000,
      absorbed: this.absorbedMass * 1000,
      held: (this.absorbedMass + mb) * 1000,
      spilled: this.lostMass * 1000,
      fines: { start: loose0 * 1000, loose: loose * 1000, moving: dust * 1000, atPaper: this.finesAtPaper * 1000, lost: this.finesLost * 1000 },
      clog: this.clogFactor(),
      co2: { start: this.gasStart * 1e6, left: gasLeft * 1e6, bubbles: bubbles * 1e6, released: this.gasReleased * 1e6, out: this.gasOutMass * 1e6, vented: this.gasVented * 1e6, froth: frothMax * 1000 },
      dry: resting > 0 ? dryM / resting : 0, // share of the grounds still dry
      crack: resting > 0 ? crackM / resting : 0, // how cracked the bed is, by mass, 0 to 1
      grounds: { bed: resting * 1000, afloat: afloat * 1000, lost: this.groundsLost * 1000, byGas: this.groundsByGas * 1000 },
      tds: ms > 0 ? ss / ms : 0,
      dripperTds: md > 0 ? sd / md : 0,
      ey: dose > 0 ? (ss * 1000) / dose : 0,
      brewTemp: md > 0 ? td / md : NaN,
      cupTemp: ms > 0 ? hs / (ms * cw) : NaN,
      bedTemp: bedC > 0 ? heatBed / bedC : NaN,
      dripperTemp: this.bodies[0].T,
      serverTemp: this.bodies[1].T,
      heat: { start: heat0, poured: this.heatIn, water: heatWater + hs, bed: heatBed, equipment: heatBodies, air: this.heatToAir, lost: this.heatLost },
    };
  }
}

export { Sim3D, kernelsReady };
