/*
 * Draws the brewing scene in three stacked canvases:
 *   bg (2D)  – backdrop, table
 *   gl (WebGL2) – the liquid: particles are splatted into a density field, which a
 *                 second pass thresholds and shades (water → coffee by concentration)
 *   fg (2D)  – coffee bed, paper filter, dripper, server, kettle
 */
import type { Sim, v60Scene } from './sim.ts';
import type { Sim3D } from './sim3d.ts';

type AnySim = Sim | Sim3D;
type Scene = ReturnType<typeof v60Scene>;
/** What the liquid is coloured by. */
export type ViewName = 'liquid' | 'speed' | 'pressure' | 'heat' | 'particles';
/** A linked shader program and its uniforms by name. */
interface Program { p: WebGLProgram; u: Record<string, WebGLUniformLocation | null> }
/** The solver is the 3D one. */
const is3D = (s: AnySim): s is Sim3D => s.is3D === true;
/** A 2D context, which a canvas only fails to give once it has another kind. */
/** A colour channel blended a share `f` of the way towards the froth of a blooming bed. */
const foam = (v: number, froth: number, f: number): number => v + (froth - v) * f;
/**
 * Where a crack runs, at (x, y) in cells: thin wavy lines a couple of cells apart that
 * break off here and there, 1 on a line and 0 between. Seed gives each side its own.
 */
const streak = (x: number, y: number, seed: number): number => {
  const u = 0.45 * x + 0.35 * Math.sin(0.9 * y + seed) + 0.2 * Math.sin(2.3 * y + 1.7 * seed);
  const d = Math.abs(u - Math.floor(u) - 0.5);
  if (d > 0.11) return 0;
  const on = 0.5 + 0.5 * Math.sin(0.55 * y + 2.1 * Math.floor(u) + seed);
  return (1 - d / 0.11) * (on > 0.35 ? 1 : on / 0.35);
};

function ctx2d(c: HTMLCanvasElement): CanvasRenderingContext2D {
  const ctx = c.getContext('2d');
  if (!ctx) throw new Error('no 2D canvas context');
  return ctx;
}
function made<T>(v: T | null, what: string): T {
  if (v === null) throw new Error(`WebGL could not create ${what}`);
  return v;
}

const MM = 1e-3;

const SPLAT_VS = `#version 300 es
in vec4 a; // x, y (metres), solute fraction, speed (m/s)
in float w; // share of a cell this particle fills in the cross-section, relative to the usual quarter
in float t; // temperature, °C / 100
uniform vec2 uScale; uniform float uSize;
out float vC; out float vS; out float vW; out float vT;
void main() {
  gl_Position = vec4(a.x * uScale.x - 1.0, a.y * uScale.y - 1.0, 0.0, 1.0);
  float grow = sqrt(clamp(w, 0.5, 2.0));
  gl_PointSize = uSize * grow; vC = a.z; vS = a.w; vW = w / (grow * grow); vT = t;
}`;
const SPLAT_FS = `#version 300 es
precision highp float;
in float vC; in float vS; in float vW; in float vT; uniform float uGain; out vec4 o;
void main() {
  vec2 d = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(d, d);
  if (r2 > 1.0) discard;
  float w = (exp(-3.0 * r2) - 0.0498) * uGain * vW;
  o = vec4(w, w * vC * 12.0, w * vS, w * vT);
}`;
const DOT_FS = `#version 300 es
precision highp float;
in float vC; in float vS; in float vW; out vec4 o;
vec3 seq(float t) {
  t = clamp(t, 0.0, 1.0);
  vec3 a = vec3(0.80, 0.88, 0.96), b = vec3(0.26, 0.55, 0.86), c = vec3(0.05, 0.16, 0.42);
  return t < 0.5 ? mix(a, b, t * 2.0) : mix(b, c, t * 2.0 - 1.0);
}
void main() {
  vec2 d = gl_PointCoord * 2.0 - 1.0;
  float a = 1.0 - smoothstep(0.55, 1.0, dot(d, d));
  o = vec4(seq(vS / 1.6) * a, a);
}`;
const QUAD_VS = `#version 300 es
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p; gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;
const COMPOSE_FS = `#version 300 es
precision highp float;
uniform sampler2D uField; uniform sampler2D uPress;
uniform vec2 uTexel; uniform int uMode; uniform float uInvGain; uniform float uPmax; uniform float uMirror;
uniform vec4 uGrid; // axis position and scene width as fractions of the view / of the solver grid
in vec2 vUv; out vec4 o;
// Single-hue sequential ramp, light to dark.
vec3 seq(float t) {
  t = clamp(t, 0.0, 1.0);
  vec3 a = vec3(0.80, 0.88, 0.96), b = vec3(0.26, 0.55, 0.86), c = vec3(0.05, 0.16, 0.42);
  return t < 0.5 ? mix(a, b, t * 2.0) : mix(b, c, t * 2.0 - 1.0);
}
void main() {
  vec4 f = texture(uField, vUv) * uInvGain;
  float d = f.r;
  float a = smoothstep(0.42, 0.80, d);
  if (a <= 0.002) { o = vec4(0.0); return; }
  float inv = 1.0 / max(f.r, 1e-4);
  if (uMode == 1) { o = vec4(seq(f.b * inv / 1.6) * a, a); return; }
  if (uMode == 3) {
    // Temperature, 50 to 95 °C: pale straw through orange to deep red.
    float h = clamp((f.a * inv * 100.0 - 50.0) / 45.0, 0.0, 1.0);
    vec3 c0 = vec3(0.99, 0.93, 0.74), c1 = vec3(0.95, 0.55, 0.22), c2 = vec3(0.60, 0.08, 0.10);
    o = vec4((h < 0.5 ? mix(c0, c1, h * 2.0) : mix(c1, c2, h * 2.0 - 1.0)) * a, a); return;
  }
  if (uMode == 2) {
    vec2 g;
    if (uMirror > 0.5) {
      // The solver holds one half of the cross-section; the other half is its mirror image.
      g = vec2(abs(vUv.x - uGrid.x) * uGrid.y + uGrid.z, vUv.y * uGrid.w);
      g.x = max(g.x, uGrid.z + 0.5 / float(textureSize(uPress, 0).x)); // stay clear of the empty columns past the axis
    } else {
      // The 3D solver's grid is a box somewhere in the picture; this is the slice through its middle.
      g = vec2((vUv.x - uGrid.x) * uGrid.y, (vUv.y - uGrid.z) * uGrid.w);
    }
    o = vec4(seq(texture(uPress, g).r / uPmax) * a, a); return;
  }
  float c = f.g * inv / 12.0;
  float t = 1.0 - exp(-c / 0.0055);
  // Clean water is blue; the first trace of coffee turns it pale, then tea, brew, near-black.
  vec3 water = vec3(0.36, 0.66, 0.90), pale = vec3(0.90, 0.86, 0.76), tea = vec3(0.78, 0.60, 0.38), brew = vec3(0.50, 0.28, 0.11), dark = vec3(0.17, 0.075, 0.03);
  vec3 col = t < 0.06 ? mix(water, pale, t / 0.06) : t < 0.22 ? mix(pale, tea, (t - 0.06) / 0.16)
           : t < 0.6 ? mix(tea, brew, (t - 0.22) / 0.38) : mix(brew, dark, (t - 0.6) / 0.4);
  float body = smoothstep(0.8, 5.0, d);
  float alpha = mix(mix(0.58, 0.72, body), 0.97, smoothstep(0.02, 0.55, t));
  // Fake lighting from the slope of the density field near the surface.
  vec2 g = vec2(texture(uField, vUv + vec2(uTexel.x, 0.0)).r - texture(uField, vUv - vec2(uTexel.x, 0.0)).r,
                texture(uField, vUv + vec2(0.0, uTexel.y)).r - texture(uField, vUv - vec2(0.0, uTexel.y)).r);
  vec2 n = -g / (length(g) + 1e-6);
  float lit = max(dot(n, normalize(vec2(-0.45, 0.9))), 0.0);
  float edge = 1.0 - smoothstep(0.8, 2.6, d);
  col = mix(col, col * 0.66, edge * 0.6 * (1.0 - lit));
  col += vec3(1.0) * edge * lit * lit * mix(0.30, 0.14, t);
  alpha = min(1.0, alpha + 0.32 * edge);
  o = vec4(col * alpha * a, alpha * a);
}`;

function compile(gl: WebGL2RenderingContext, vs: string, fs: string): Program {
  const mk = (type: GLenum, src: string): WebGLShader => {
    const s = made(gl.createShader(type), 'a shader');
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? 'shader did not compile');
    return s;
  };
  const p = made(gl.createProgram(), 'a program');
  gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs));
  gl.bindAttribLocation(p, 0, 'a');
  gl.bindAttribLocation(p, 1, 'w');
  gl.bindAttribLocation(p, 2, 't');
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) ?? 'program did not link');
  const u: Program['u'] = {};
  const n: number = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) { const info = made(gl.getActiveUniform(p, i), 'uniform info'); u[info.name] = gl.getUniformLocation(p, info.name); }
  return { p, u };
}

/** A stage canvas the page is known to have. */
function canvas(stage: HTMLElement, sel: string): HTMLCanvasElement {
  const c = stage.querySelector<HTMLCanvasElement>(sel);
  if (!c) throw new Error(`${sel} is missing from the stage`);
  return c;
}

class Renderer {
  stage: HTMLElement;
  scene: Scene;
  bg: HTMLCanvasElement;
  glc: HTMLCanvasElement;
  fg: HTMLCanvasElement;
  bgx: CanvasRenderingContext2D;
  fgx: CanvasRenderingContext2D;
  staticFg: HTMLCanvasElement;
  bedImg: HTMLCanvasElement;
  grain: HTMLCanvasElement;
  view: ViewName;
  /** Canvas size in device pixels, and device pixels per metre. */
  pw: number; ph: number; S = 1;
  /** Vertex data for the liquid: six floats per vertex. */
  buf: Float32Array;
  // WebGL, when there is WebGL2; otherwise the liquid is drawn as dots on g2.
  gl: WebGL2RenderingContext | null = null;
  g2: CanvasRenderingContext2D | null = null;
  glFailed = false;
  floatTarget = false;
  splat!: Program; dots!: Program; compose!: Program;
  vbo: WebGLBuffer | null = null;
  vao: WebGLVertexArrayObject | null = null;
  emptyVao: WebGLVertexArrayObject | null = null;
  fieldTex: WebGLTexture | null = null;
  fbo: WebGLFramebuffer | null = null;
  pressTex: WebGLTexture | null = null;
  /** Size of the density field, half the canvas. */
  fw = 2; fh = 2;
  pbuf?: Float32Array;
  // Scratch for the bed picture and the view from above.
  bedA?: Float32Array; bedW?: Float32Array; bedB?: Float32Array; bedK?: Float32Array;
  topM?: Float32Array; topC?: Float32Array; topBed?: Float32Array; topWet?: Float32Array;
  topImg?: HTMLCanvasElement; topData?: ImageData;
  _lastScene?: AnySim;

  constructor(stage: HTMLElement, scene: Scene) {
    this.stage = stage;
    this.scene = scene;
    this.bg = canvas(stage, 'canvas.bg');
    this.glc = canvas(stage, 'canvas.gl');
    this.fg = canvas(stage, 'canvas.fg');
    this.bgx = ctx2d(this.bg);
    this.fgx = ctx2d(this.fg);
    this.staticFg = document.createElement('canvas');
    this.bedImg = document.createElement('canvas');
    this.grain = this._makeGrain();
    this.view = 'liquid';
    this.pw = 0; this.ph = 0;
    this.buf = new Float32Array(5 * 2048);
    this._initGL();
  }

  _initGL(): void {
    let gl: WebGL2RenderingContext | null = null;
    try { gl = this.glc.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false }); } catch (e) { gl = null; }
    this.gl = gl;
    if (!gl) { this.g2 = this.glc.getContext('2d'); return; }
    try {
      this.floatTarget = !!gl.getExtension('EXT_color_buffer_float');
      this.splat = compile(gl, SPLAT_VS, SPLAT_FS);
      this.dots = compile(gl, SPLAT_VS, DOT_FS);
      this.compose = compile(gl, QUAD_VS, COMPOSE_FS);
      this.vbo = gl.createBuffer();
      this.vao = gl.createVertexArray();
      gl.bindVertexArray(this.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 24, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 24, 16);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 24, 20);
      gl.bindVertexArray(null);
      this.emptyVao = gl.createVertexArray();
      this.fieldTex = gl.createTexture();
      this.fbo = gl.createFramebuffer();
      this.pressTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.pressTex);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]] as const) gl.texParameteri(gl.TEXTURE_2D, k, v);
    } catch (e) {
      console.error('WebGL setup failed, falling back to 2D dots:', e);
      this.gl = null;
      this.glFailed = true;
    }
  }

  /** Match the canvases to the stage's size on screen. Returns true if anything changed. */
  resize(): boolean {
    const r = this.stage.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pw = Math.max(2, Math.round(r.width * dpr)), ph = Math.max(2, Math.round(r.height * dpr));
    if (pw === this.pw && ph === this.ph) return false;
    this.pw = pw; this.ph = ph;
    for (const c of [this.bg, this.glc, this.fg, this.staticFg]) { c.width = pw; c.height = ph; }
    this.S = ph / this.scene.height; // device px per metre
    const gl = this.gl;
    if (gl) {
      this.fw = Math.max(2, pw >> 1); this.fh = Math.max(2, ph >> 1);
      gl.bindTexture(gl.TEXTURE_2D, this.fieldTex);
      if (this.floatTarget) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, this.fw, this.fh, 0, gl.RGBA, gl.HALF_FLOAT, null);
      else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, this.fw, this.fh, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]] as const) gl.texParameteri(gl.TEXTURE_2D, k, v);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.fieldTex, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }
    this._drawBackground();
    this._drawStatic();
    return true;
  }

  /** Scene metres (y up) → device pixels. */
  _metres(ctx: CanvasRenderingContext2D): void { ctx.setTransform(this.S, 0, 0, -this.S, 0, this.ph); }
  _pixels(ctx: CanvasRenderingContext2D): void { ctx.setTransform(1, 0, 0, 1, 0, 0); }

  _drawBackground(): void {
    const ctx = this.bgx, { pw, ph, scene } = this;
    this._pixels(ctx);
    // One warm key light, high and to the left; the paper falls away towards the bench.
    const g = ctx.createRadialGradient(pw * 0.3, ph * 0.08, ph * 0.04, pw * 0.5, ph * 0.52, ph * 0.9);
    g.addColorStop(0, '#fdfaf4'); g.addColorStop(0.52, '#f7f0e3'); g.addColorStop(1, '#efe5d3');
    ctx.fillStyle = g; ctx.fillRect(0, 0, pw, ph);
    this._metres(ctx);
    const sv = scene.server;
    // Contact shadow on the bench, and the pale tint that makes the empty server a volume.
    ctx.save();
    ctx.translate((sv.x0 + sv.x1) / 2, scene.tableY);
    ctx.scale(1, 0.16);
    const sh = ctx.createRadialGradient(0, 0, 0, 0, 0, 52 * MM);
    sh.addColorStop(0, 'rgba(74, 52, 24, 0.20)'); sh.addColorStop(0.55, 'rgba(74, 52, 24, 0.07)'); sh.addColorStop(1, 'rgba(74, 52, 24, 0)');
    ctx.fillStyle = sh; ctx.beginPath(); ctx.arc(0, 0, 52 * MM, 0, 6.2832); ctx.fill();
    ctx.restore();
    // Table
    ctx.fillStyle = '#e7dbc5'; ctx.fillRect(0, 0, scene.width, scene.tableY);
    ctx.fillStyle = '#d3c2a6'; ctx.fillRect(0, scene.tableY - 0.5 * MM, scene.width, 0.5 * MM);
    ctx.fillStyle = 'rgba(255, 253, 247, 0.55)'; ctx.fillRect(0, scene.tableY - 0.85 * MM, scene.width, 0.35 * MM);
    // Soft tint inside the server so the glass reads as a volume
    ctx.fillStyle = 'rgba(255, 255, 255, 0.08)';
    ctx.fillRect(sv.x0, sv.floor, sv.x1 - sv.x0, sv.rim - sv.floor);
  }

  _capsules(ctx: CanvasRenderingContext2D, kind: string, grow: number, style: string): void {
    ctx.lineCap = 'round'; ctx.strokeStyle = style;
    for (const c of this.scene.capsules) {
      if (c.kind !== kind) continue;
      ctx.lineWidth = Math.max(0.1 * MM, 2 * c.r + grow);
      ctx.beginPath(); ctx.moveTo(c.ax, c.ay); ctx.lineTo(c.bx, c.by); ctx.stroke();
    }
  }

  /** Everything in front of the liquid that never changes: glass, dripper, paper. */
  _drawStatic(): void {
    const ctx = ctx2d(this.staticFg), { scene } = this;
    const cone = scene.cone, sv = scene.server;
    this._pixels(ctx); ctx.clearRect(0, 0, this.pw, this.ph);
    this._metres(ctx);

    // Server glass: one quiet edge with a highlight inside it.
    this._capsules(ctx, 'glass', -1.0 * MM, 'rgba(118, 143, 153, 0.72)');
    this._capsules(ctx, 'glass', -2.5 * MM, 'rgba(255, 255, 255, 0.9)');
    // The open rim, edge on.
    ctx.lineCap = 'round';
    ctx.strokeStyle = 'rgba(150, 170, 178, 0.36)'; ctx.lineWidth = 0.55 * MM;
    ctx.beginPath(); ctx.moveTo(sv.x0 - 1.5 * MM, sv.rim); ctx.lineTo(sv.x1 + 1.5 * MM, sv.rim); ctx.stroke();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)'; ctx.lineWidth = 0.2 * MM;
    ctx.beginPath(); ctx.moveTo(sv.x0 - 1.5 * MM, sv.rim + 0.35 * MM); ctx.lineTo(sv.x1 + 1.5 * MM, sv.rim + 0.35 * MM); ctx.stroke();

    // A quiet reflection down the inside of the server, so the empty box has depth.
    ctx.lineCap = 'round';
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)'; ctx.lineWidth = 0.4 * MM;
    ctx.beginPath(); ctx.moveTo(sv.x0 + 4 * MM, sv.floor + 7 * MM); ctx.lineTo(sv.x0 + 4 * MM, sv.rim - 10 * MM); ctx.stroke();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.28)'; ctx.lineWidth = 0.3 * MM;
    ctx.beginPath(); ctx.moveTo(sv.x1 - 4 * MM, sv.floor + 12 * MM); ctx.lineTo(sv.x1 - 4 * MM, sv.rim - 14 * MM); ctx.stroke();

    // Paper filter: lines just inside the cone, standing a little proud of the rim.
    const tan = cone.tan, top = cone.yTop + 7 * MM, tip = cone.yOut - 0.8 * MM, inset = 0.45 * MM;
    const rAt = (y: number): number => cone.rOut + (y - cone.yOut) * tan - inset;
    const paper = (w: number, style: string): void => {
      ctx.lineWidth = w; ctx.strokeStyle = style; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(cone.cx - rAt(top), top); ctx.lineTo(cone.cx - rAt(tip), tip);
      ctx.lineTo(cone.cx + rAt(tip), tip); ctx.lineTo(cone.cx + rAt(top), top);
      ctx.stroke();
    };
    paper(1.5 * MM, 'rgba(110, 88, 64, 0.30)');
    paper(0.95 * MM, 'rgba(255, 252, 244, 0.95)');
    // The far rim of the paper, seen as a shallow arc.
    ctx.lineWidth = 0.7 * MM; ctx.strokeStyle = 'rgba(255, 252, 244, 0.9)';
    ctx.beginPath(); ctx.moveTo(cone.cx - rAt(top), top); ctx.quadraticCurveTo(cone.cx, top + 1.1 * MM, cone.cx + rAt(top), top); ctx.stroke();

    // Dripper glass: a thin dark outline around a clear wall, not a dark stick.
    this._capsules(ctx, 'dripper', -1.5 * MM, 'rgba(118, 143, 153, 0.66)');
    this._capsules(ctx, 'dripper', -3.0 * MM, 'rgba(255, 255, 255, 0.8)');
    // The lip of the cone.
    ctx.strokeStyle = 'rgba(150, 168, 175, 0.34)'; ctx.lineWidth = 0.55 * MM;
    ctx.beginPath(); ctx.moveTo(cone.cx - cone.rTop, cone.yTop); ctx.lineTo(cone.cx + cone.rTop, cone.yTop); ctx.stroke();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.8)'; ctx.lineWidth = 0.2 * MM;
    ctx.beginPath(); ctx.moveTo(cone.cx - cone.rTop, cone.yTop + 0.4 * MM); ctx.lineTo(cone.cx + cone.rTop, cone.yTop + 0.4 * MM); ctx.stroke();

    // Graduations beside the server: grams of water in a round server of this width.
    const rad = (sv.x1 - sv.x0) / 2;
    const perGram = 1e-6 / (Math.PI * rad * rad); // metres of depth per gram
    const gx = sv.x0 - 3 * MM;
    ctx.strokeStyle = 'rgba(70, 85, 92, 0.6)'; ctx.lineWidth = 0.35 * MM; ctx.lineCap = 'butt';
    const labels: [number, number][] = [];
    for (let gm = 50; sv.floor + gm * perGram < sv.rim - 6 * MM; gm += 50) {
      const y = sv.floor + gm * perGram, major = gm % 100 === 0;
      ctx.beginPath(); ctx.moveTo(gx - (major ? 4.5 : 2.5) * MM, y); ctx.lineTo(gx - 0.8 * MM, y); ctx.stroke();
      if (major) labels.push([gm, y]);
    }
    this._pixels(ctx);
    ctx.fillStyle = 'rgba(126, 114, 96, 0.95)';
    ctx.font = `${Math.max(8, Math.round(3.4 * MM * this.S))}px "JetBrains Mono", ui-monospace, "SF Mono", monospace`;
    ctx.textBaseline = 'middle'; ctx.textAlign = 'right';
    for (const [gm, y] of labels) ctx.fillText(String(gm), (gx - 6 * MM) * this.S, this.ph - y * this.S);
    if (labels.length) {
      const lastY = labels[labels.length - 1][1];
      ctx.fillStyle = 'rgba(160, 146, 124, 0.9)';
      ctx.fillText('g', (gx - 6 * MM) * this.S, this.ph - (lastY + 2.8 * MM) * this.S);
    }
    ctx.textAlign = 'left';
  }

  _makeGrain(): HTMLCanvasElement {
    const c = document.createElement('canvas');
    c.width = c.height = 96;
    const x = ctx2d(c);
    let s = 12345;
    const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
    for (let i = 0; i < 900; i++) {
      const light = rnd() < 0.45;
      x.fillStyle = light ? `rgba(255, 226, 190, ${0.05 + rnd() * 0.16})` : `rgba(20, 8, 2, ${0.08 + rnd() * 0.22})`;
      const r = 0.5 + rnd() * 1.5;
      x.beginPath(); x.arc(rnd() * 96, rnd() * 96, r, 0, 6.2832); x.fill();
    }
    return c;
  }

  /**
   * The coffee bed, drawn from the grounds the solver holds in each cell, so it
   * changes shape as the pour digs into it. Dry grounds darken as they wet.
   */
  _drawBed(ctx: CanvasRenderingContext2D, sim: Sim, opacity: number): void {
    const { scene, S, ph } = this;
    const cone = scene.cone;
    const h = sim.h, nx = sim.nx, pad = sim.pad, K = 4;
    const { theta, wet, gMax, bub } = sim;
    const j0 = Math.max(0, sim.jLow - 1), j1 = Math.min(sim.ny - 1, sim.jBedTop + 2);
    const yTop = Math.min((j1 + 1) * h, cone.yTop), rTop = scene.coneRadius(yTop);
    const m = Math.min(nx - pad - 1, Math.ceil(rTop / h) + 2), hh = j1 - j0 + 1;
    // Grounds and their wetness in the half the solver holds, carried past the paper so the smoothed rim does not fade out.
    if (!this.bedA || !this.bedW || !this.bedB || !this.bedK || this.bedA.length < m * hh) { this.bedA = new Float32Array(m * hh); this.bedW = new Float32Array(m * hh); this.bedB = new Float32Array(m * hh); this.bedK = new Float32Array(m * hh); }
    const A = this.bedA, W = this.bedW, B = this.bedB, Kc = this.bedK, crack = sim.crack;
    for (let j = j0; j <= j1; j++) {
      const jj = Math.max(j, sim.jLow);
      let last = -1;
      for (let i = pad; i < pad + m && gMax[i + jj * nx] > 0; i++) last = i;
      for (let i = 0; i < m; i++) {
        const c = Math.min(pad + i, last) + jj * nx, t = last < 0 ? 0 : Math.min(1, theta[c]);
        A[i + (j - j0) * m] = t; W[i + (j - j0) * m] = last < 0 ? 0 : t * Math.min(1, wet[c]); B[i + (j - j0) * m] = last < 0 ? 0 : t * bub[c]; Kc[i + (j - j0) * m] = last < 0 ? 0 : t * crack[c];
      }
    }
    // A few pixels per cell, interpolated: the solver's cells would show as steps otherwise.
    const w = 2 * m * K, hp = hh * K;
    const img = this.bedImg;
    if (img.width !== w || img.height !== hp) { img.width = w; img.height = hp; }
    const ictx = ctx2d(img);
    const data = ictx.createImageData(w, hp);
    const px = data.data;
    for (let sy = 0; sy < hp; sy++) {
      const fy = Math.min(hh - 1, Math.max(0, (sy + 0.5) / K - 0.5));
      const r0 = Math.min(hh - 2, fy | 0), ty = fy - r0, row = (hp - 1 - sy) * w;
      for (let sx = 0; sx < m * K; sx++) {
        const fx = Math.min(m - 1, Math.max(0, (sx + 0.5) / K - 0.5));
        const i0 = Math.min(m - 2, fx | 0), tx = fx - i0, k = i0 + r0 * m;
        const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
        const th = w00 * A[k] + w10 * A[k + 1] + w01 * A[k + m] + w11 * A[k + m + 1];
        let e = (th - 0.35) / 0.3;
        e = e < 0 ? 0 : e > 1 ? 1 : e;
        if (e === 0) continue;
        const wt = (w00 * W[k] + w10 * W[k + 1] + w01 * W[k + m] + w11 * W[k + m + 1]) / th;
        // Grounds full of bubbles froth up paler, as a blooming bed does, but stay darker than dry ones.
        const fb = Math.min(1, 0.9 * (w00 * B[k] + w10 * B[k + 1] + w01 * B[k + m] + w11 * B[k + m + 1]) / th);
        // A darker skin where the grounds end.
        const skin = 1 - 0.3 * (1 - Math.min(1, Math.max(0, (th - 0.5) / 0.4)));
        const cr = foam(154 + (52 - 154) * wt, 186, fb) * skin, cg = foam(113 + (28 - 113) * wt, 136, fb) * skin, cb = foam(73 + (15 - 73) * wt, 92, fb) * skin;
        const al = Math.round(255 * e * e * (3 - 2 * e));
        // Cracks the gas has opened show as dark streaks, different on each side of the axis.
        const ck = Math.min(1, 1.5 * (w00 * Kc[k] + w10 * Kc[k + 1] + w01 * Kc[k + m] + w11 * Kc[k + m + 1]) / th);
        for (let t = 0; t < 2; t++) {
          const ii = t ? m * K - 1 - sx : m * K + sx, o = (row + ii) * 4;
          const dk = ck > 0.02 ? 1 - 0.7 * ck * streak(sx / K, fy, 3.7 * t) : 1;
          px[o] = cr * dk; px[o + 1] = cg * dk; px[o + 2] = cb * dk; px[o + 3] = al;
        }
      }
    }
    ictx.putImageData(data, 0, 0);

    ctx.save();
    this._metres(ctx);
    const yA = cone.yOut - 0.4 * MM, rA = cone.rOut - 0.3 * MM, rB = rTop - 0.3 * MM;
    ctx.beginPath();
    ctx.moveTo(cone.cx - rA, yA); ctx.lineTo(cone.cx + rA, yA);
    ctx.lineTo(cone.cx + rB, yTop); ctx.lineTo(cone.cx - rB, yTop); ctx.closePath();
    ctx.clip();
    this._pixels(ctx);
    ctx.globalAlpha = opacity;
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, (cone.cx - m * h) * S, ph - (j1 + 1) * h * S, 2 * m * h * S, hh * h * S);
    // Grain, only where there are grounds.
    ctx.globalCompositeOperation = 'source-atop';
    ctx.fillStyle = ctx.createPattern(this.grain, 'repeat') ?? 'transparent';
    ctx.fillRect(0, 0, this.pw, this.ph);
    ctx.restore();
    ctx.globalAlpha = 1;
  }

  /**
   * Froth from the bloom's gas, on the water along the cut (or on the grounds, where the
   * water has gone). Drawn to scale: a millimetre of froth is a millimetre band.
   */
  _drawFroth(ctx: CanvasRenderingContext2D, sim: AnySim): void {
    const { froth, type, dens, theta, gMax, h } = sim;
    const xs: number[] = [], ys: number[] = [], ts: number[] = [];
    // The surface of column `col` (its cells `up` apart, from row jLow): the top of the water
    // standing on the grounds, or the grounds themselves. A column that runs up into the stream
    // is left bare: the pour breaks the froth up where it lands.
    const surface = (col: number, up: number, norm: number): number => {
      let j = sim.jLow, top = -1;
      for (; j <= sim.jBedTop + 1 && j < sim.ny; j++) { const c = col + j * up; if (gMax[c] > 0 && theta[c] > 0.02) top = j; }
      if (top < 0) return NaN;
      const cb = col + top * up;
      let y = top + Math.min(1, theta[cb]);
      for (j = top + 1; j < sim.ny && type[col + j * up] === 1; j++) {
        if ((j - top) * h > 0.04) return NaN;
        y = j + Math.min(1, dens[col + j * up] * norm);
      }
      return y * h;
    };
    if (is3D(sim)) {
      const kc = (sim.nz - 1) >> 1, base = kc * sim.sz;
      for (let i = 1; i < sim.nx - 1; i++) {
        xs.push(sim.ox + (i + 0.5) * h); ys.push(sim.oy + surface(base + i, sim.sy, 1)); ts.push(froth[i + kc * sim.sy]);
      }
    } else {
      for (let i = sim.nx - 1; i >= sim.pad; i--) { xs.push(sim.x0 - ((i + 0.5) * h - sim.xoff)); ys.push(surface(i, sim.nx, sim.fillNorm[i])); ts.push(froth[i]); }
      for (let i = sim.pad; i < sim.nx; i++) { xs.push(sim.x0 + ((i + 0.5) * h - sim.xoff)); ys.push(surface(i, sim.nx, sim.fillNorm[i])); ts.push(froth[i]); }
    }
    // Froth flows out level, so the column-to-column steps are smoothed over.
    const raw = ts.slice();
    for (let a = 1; a < ts.length - 1; a++) if (raw[a] > 0) ts[a] = 0.25 * raw[a - 1] + 0.5 * raw[a] + 0.25 * raw[a + 1];
    this._metres(ctx);
    ctx.save();
    const n = xs.length, min = 0.05e-3;
    for (let a = 0; a < n; a++) {
      if (!(ts[a] > min) || !(ys[a] === ys[a])) continue;
      // A run of columns with froth on them, as one band.
      let b = a;
      while (b + 1 < n && ts[b + 1] > min && ys[b + 1] === ys[b + 1]) b++;
      const x0 = xs[a] - 0.5 * h, x1 = xs[b] + 0.5 * h;
      ctx.beginPath();
      ctx.moveTo(x0, ys[a]);
      for (let k = a; k <= b; k++) ctx.lineTo(xs[k], ys[k]);
      ctx.lineTo(x1, ys[b]); ctx.lineTo(x1, ys[b] + ts[b]);
      for (let k = b; k >= a; k--) ctx.lineTo(xs[k], ys[k] + ts[k]);
      ctx.lineTo(x0, ys[a] + ts[a]); ctx.closePath();
      ctx.fillStyle = 'rgba(226, 204, 168, 0.92)'; ctx.fill();
      // A few bubbles in the thicker froth, fixed to their column so they do not flicker.
      ctx.fillStyle = 'rgba(255, 250, 240, 0.75)';
      for (let k = a; k <= b; k++) {
        const t = ts[k];
        if (t < 0.6e-3) continue;
        const hsh = (((k + 1) * 2654435761) >>> 0) / 4294967296, r = Math.min(0.45e-3, 0.25 * t);
        ctx.beginPath(); ctx.arc(xs[k] + (hsh - 0.5) * h, ys[k] + t * (0.3 + 0.4 * hsh), r, 0, 2 * Math.PI); ctx.fill();
      }
      a = b;
    }
    ctx.restore();
  }

  /** A still line under the falling water, so the stream reads as one thread rather than beads. */
  _drawStream(ctx: CanvasRenderingContext2D, sim: AnySim): void {
    if (!sim.pouring || sim.flow <= 0) return;
    if (sim.ky > this.scene.height - 0.5 * MM) return;
    // Stop at the bed the solver actually has, which the swelling lifts above its dry height.
    const floor = is3D(sim) ? sim.oy + (sim.jBedTop + 1) * sim.h : (sim.jBedTop + 1) * sim.h;
    if (sim.ky <= floor) return;
    this._metres(ctx);
    ctx.save();
    ctx.lineCap = 'butt';
    const grad = ctx.createLinearGradient(sim.kx, sim.ky, sim.kx, floor);
    grad.addColorStop(0, 'rgba(146, 198, 232, 0.62)');
    grad.addColorStop(1, 'rgba(214, 236, 250, 0.5)');
    ctx.strokeStyle = grad;
    ctx.lineWidth = 2.4 * MM;
    ctx.beginPath(); ctx.moveTo(sim.kx, sim.ky); ctx.lineTo(sim.kx, floor); ctx.stroke();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.5)';
    ctx.lineWidth = 0.8 * MM;
    ctx.beginPath(); ctx.moveTo(sim.kx - 0.6 * MM, sim.ky); ctx.lineTo(sim.kx - 0.6 * MM, floor); ctx.stroke();
    ctx.restore();
  }

  /** Grounds the water has lifted off the bed and is carrying, as specks. */
  _drawGrounds(ctx: CanvasRenderingContext2D, sim: Sim): void {
    const { px, py, pm, pg, pe, x0, xoff } = sim, S = this.S, ph = this.ph;
    const np = sim.n, d = Math.max(1.5, 0.55 * MM * S), half = 0.5 * d;
    this._pixels(ctx);
    for (let p = 0; p < np; p++) {
      const load = pg[p] / pm[p];
      if (load < 0.002 || pe[p] > 0) continue;
      const r = (px[p] - xoff) * S, y = ph - py[p] * S - half;
      // Keep each speck where it is on its ring from frame to frame.
      const jit = (((p * 2654435761) >>> 0) / 4294967296 - 0.5) * 0.9 * MM * S;
      ctx.fillStyle = `rgba(58, 32, 16, ${Math.min(0.9, 0.25 + load * 22).toFixed(2)})`;
      ctx.fillRect(x0 * S + r + jit - half, y, d, d);
      ctx.fillRect(x0 * S - r - jit - half, y, d, d);
    }
  }

  /** The bed as the 3D solver has it, on the cut through the middle of the dripper: both sides are their own. */
  _drawBed3D(ctx: CanvasRenderingContext2D, sim: Sim3D, opacity: number): void {
    const { scene, S, ph } = this;
    const cone = scene.cone;
    const h = sim.h, sy = sim.sy, K = 4;
    const { theta, wet, gMax, bub } = sim;
    const ic = (sim.nx - 1) >> 1, base = ((sim.nz - 1) >> 1) * sim.sz;
    const j0 = Math.max(0, sim.jLow - 1), j1 = Math.min(sim.ny - 1, sim.jBedTop + 2);
    const yTop = Math.min(sim.oy + (j1 + 1) * h, cone.yTop), rTop = scene.coneRadius(yTop);
    const m = Math.min(ic - 1, Math.ceil(rTop / h) + 2), cols = 2 * m + 1, hh = j1 - j0 + 1;
    if (!this.bedA || !this.bedW || !this.bedB || !this.bedK || this.bedA.length < cols * hh) { this.bedA = new Float32Array(cols * hh); this.bedW = new Float32Array(cols * hh); this.bedB = new Float32Array(cols * hh); this.bedK = new Float32Array(cols * hh); }
    const A = this.bedA, W = this.bedW, B = this.bedB, Kc = this.bedK, crack = sim.crack;
    for (let j = j0; j <= j1; j++) {
      const jj = Math.max(j, sim.jLow), row = jj * sy + base;
      // The run of cells that can hold grounds, carried past the paper so the smoothed rim does not fade out.
      let lo = ic + 1, hi = ic;
      if (gMax[ic + row] > 0) { lo = ic; while (lo > ic - m && gMax[lo - 1 + row] > 0) lo--; while (hi < ic + m && gMax[hi + 1 + row] > 0) hi++; }
      for (let a = 0; a < cols; a++) {
        const c = Math.min(Math.max(ic - m + a, lo), hi) + row, t = hi < lo ? 0 : Math.min(1, theta[c]);
        A[a + (j - j0) * cols] = t; W[a + (j - j0) * cols] = hi < lo ? 0 : t * Math.min(1, wet[c]); B[a + (j - j0) * cols] = hi < lo ? 0 : t * bub[c]; Kc[a + (j - j0) * cols] = hi < lo ? 0 : t * crack[c];
      }
    }
    const w = cols * K, hp = hh * K;
    const img = this.bedImg;
    if (img.width !== w || img.height !== hp) { img.width = w; img.height = hp; }
    const ictx = ctx2d(img);
    const data = ictx.createImageData(w, hp);
    const px = data.data;
    for (let sy2 = 0; sy2 < hp; sy2++) {
      const fy = Math.min(hh - 1, Math.max(0, (sy2 + 0.5) / K - 0.5));
      const r0 = Math.min(hh - 2, fy | 0), ty = fy - r0, row = (hp - 1 - sy2) * w;
      for (let sx = 0; sx < w; sx++) {
        const fx = Math.min(cols - 1, Math.max(0, (sx + 0.5) / K - 0.5));
        const i0 = Math.min(cols - 2, fx | 0), tx = fx - i0, k = i0 + r0 * cols;
        const w00 = (1 - tx) * (1 - ty), w10 = tx * (1 - ty), w01 = (1 - tx) * ty, w11 = tx * ty;
        const th = w00 * A[k] + w10 * A[k + 1] + w01 * A[k + cols] + w11 * A[k + cols + 1];
        let e = (th - 0.35) / 0.3;
        e = e < 0 ? 0 : e > 1 ? 1 : e;
        if (e === 0) continue;
        const wt = (w00 * W[k] + w10 * W[k + 1] + w01 * W[k + cols] + w11 * W[k + cols + 1]) / th;
        const fb = Math.min(1, 0.9 * (w00 * B[k] + w10 * B[k + 1] + w01 * B[k + cols] + w11 * B[k + cols + 1]) / th);
        const skin = 1 - 0.3 * (1 - Math.min(1, Math.max(0, (th - 0.5) / 0.4)));
        const o = (row + sx) * 4;
        const ck = Math.min(1, 1.5 * (w00 * Kc[k] + w10 * Kc[k + 1] + w01 * Kc[k + cols] + w11 * Kc[k + cols + 1]) / th);
        const dk = skin * (ck > 0.02 ? 1 - 0.7 * ck * streak(sx / K, fy, 0) : 1);
        px[o] = foam(154 + (52 - 154) * wt, 186, fb) * dk; px[o + 1] = foam(113 + (28 - 113) * wt, 136, fb) * dk; px[o + 2] = foam(73 + (15 - 73) * wt, 92, fb) * dk;
        px[o + 3] = Math.round(255 * e * e * (3 - 2 * e));
      }
    }
    ictx.putImageData(data, 0, 0);

    ctx.save();
    this._metres(ctx);
    const yA = cone.yOut - 0.4 * MM, rA = cone.rOut - 0.3 * MM, rB = rTop - 0.3 * MM;
    ctx.beginPath();
    ctx.moveTo(cone.cx - rA, yA); ctx.lineTo(cone.cx + rA, yA);
    ctx.lineTo(cone.cx + rB, yTop); ctx.lineTo(cone.cx - rB, yTop); ctx.closePath();
    ctx.clip();
    this._pixels(ctx);
    ctx.globalAlpha = opacity;
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, (sim.ox + (ic - m) * h) * S, ph - (sim.oy + (j1 + 1) * h) * S, cols * h * S, hh * h * S);
    ctx.globalCompositeOperation = 'source-atop';
    ctx.fillStyle = ctx.createPattern(this.grain, 'repeat') ?? 'transparent';
    ctx.fillRect(0, 0, this.pw, this.ph);
    ctx.restore();
    ctx.globalAlpha = 1;
  }

  /** Grounds being carried, in the slab the picture cuts through. */
  _drawGrounds3D(ctx: CanvasRenderingContext2D, sim: Sim3D): void {
    const { px, py, pz, pm, pg, ox, oy, zoff } = sim, S = this.S, ph = this.ph;
    const np = sim.n, d = Math.max(1.5, 0.55 * MM * S), half = 0.5 * d, slab = 0.75 * sim.h;
    this._pixels(ctx);
    for (let p = 0; p < np; p++) {
      const load = pg[p] / pm[p];
      if (load < 0.002) continue;
      const z = pz[p] - zoff;
      if (z > slab || z < -slab) continue;
      ctx.fillStyle = `rgba(58, 32, 16, ${Math.min(0.9, 0.25 + load * 22).toFixed(2)})`;
      ctx.fillRect((ox + px[p]) * S - half, ph - (oy + py[p]) * S - half, d, d);
    }
  }

  _drawKettle(ctx: CanvasRenderingContext2D, kx: number, ky: number, angle: number): void {
    this._metres(ctx);
    ctx.save();
    // The body stops above the dripper's rim; lower than that, only the spout reaches down.
    const m = MM, yBody = Math.max(ky, this.scene.kettle.minY), reach = yBody - ky;
    ctx.translate(kx, yBody);
    if (reach > 0) angle *= Math.max(0, 1 - reach / (20 * m));
    const dx = -Math.sin(angle), dy = -Math.cos(angle);
    const neck = (): void => {
      ctx.beginPath();
      ctx.moveTo(66 * m, -14 * m);
      ctx.bezierCurveTo(42 * m, -17 * m, 50 * m, 30 * m, 25 * m, 31 * m);
      ctx.bezierCurveTo(9 * m, 31.5 * m, -dx * 17 * m, -dy * 17 * m, 0, 0);
      if (reach > 0) ctx.lineTo(0, -reach);
    };
    ctx.lineCap = 'butt'; ctx.lineJoin = 'round';
    neck(); ctx.lineWidth = 6.3 * m; ctx.strokeStyle = '#171411'; ctx.stroke();
    neck(); ctx.lineWidth = 5.1 * m; ctx.strokeStyle = '#302b25'; ctx.stroke();
    neck(); ctx.lineWidth = 0.9 * m; ctx.strokeStyle = 'rgba(255,255,255,0.18)'; ctx.stroke();
    // Body (mostly off the right edge)
    const bx = 58 * m, by = -24 * m, bw = 90 * m, bh = 64 * m, r = 9 * m;
    const body = (): void => {
      ctx.beginPath();
      ctx.moveTo(bx + r, by); ctx.lineTo(bx + bw, by); ctx.lineTo(bx + bw, by + bh);
      ctx.lineTo(bx + r * 1.4, by + bh);
      ctx.quadraticCurveTo(bx + 4 * m, by + bh, bx + 3 * m, by + bh - r);
      ctx.lineTo(bx, by + r); ctx.quadraticCurveTo(bx, by, bx + r, by); ctx.closePath();
    };
    const grad = ctx.createLinearGradient(bx, 0, bx + 46 * m, 0);
    grad.addColorStop(0, '#4a443c'); grad.addColorStop(0.22, '#2e2a24'); grad.addColorStop(0.58, '#1c1916'); grad.addColorStop(0.86, '#302b25'); grad.addColorStop(1, '#4c453b');
    body(); ctx.fillStyle = grad; ctx.fill();
    ctx.lineWidth = 0.4 * m; ctx.strokeStyle = '#0f0d0b'; ctx.stroke();
    ctx.fillStyle = 'rgba(255,255,255,0.14)'; ctx.fillRect(bx + 6 * m, by + 4 * m, 1.2 * m, bh - 8 * m);
    ctx.fillStyle = '#a87844'; ctx.fillRect(bx + 4 * m, by + bh, bw, 1.3 * m);
    ctx.fillStyle = 'rgba(240, 217, 184, 0.35)'; ctx.fillRect(bx + 4 * m, by + bh + 1.3 * m, bw, 0.35 * m);
    ctx.restore();
  }

  /** The kettle is above the top of the picture: its stream comes in from the edge, with a note of how high it is. */
  _drawHighPour(ctx: CanvasRenderingContext2D, sim: AnySim): void {
    this._pixels(ctx);
    const S = this.S, x = sim.kx * S, y = this.ph - sim.kyIn * S;
    if (sim.pouring && sim.flow > 0) {
      const vOut = sim.flow * 1e-3 / (sim.rho * Math.PI * sim.streamR * sim.streamR);
      const v = Math.sqrt(vOut * vOut + 2 * sim.g * (sim.ky - sim.kyIn));
      const w = Math.max(1.5, 2 * sim.streamR * Math.sqrt(vOut / v) * S);
      ctx.fillStyle = 'rgba(96, 170, 228, 0.78)';
      ctx.fillRect(x - w / 2, 0, w, Math.max(0, y));
    }
    const top = this.scene.bedTop ? this.scene.bedTop() : 0;
    const size = Math.max(8, Math.round(3.6 * MM * S));
    ctx.font = `${size}px ui-sans-serif, system-ui, sans-serif`;
    ctx.fillStyle = 'rgba(70, 60, 50, 0.85)'; ctx.textBaseline = 'top'; ctx.textAlign = 'left';
    ctx.fillText(`\u2191 kettle ${Math.round((sim.ky - top) * 100)} cm above the bed`, x + 5 * MM * S, 3 * MM * S);
  }

  /**
   * @param sim     the solver
   * @param state   { view: 'liquid'|'speed'|'pressure'|'particles' }
   */
  draw(sim: AnySim, state: { view?: ViewName }): void {
    if (this.resize() === false && this._lastScene !== sim) { this._drawStatic(); }
    this._lastScene = sim;
    const view = state.view || 'liquid';
    if (this.gl) this._drawLiquidGL(this.gl, sim, view); else this._drawLiquid2D(sim);

    const ctx = this.fgx;
    this._pixels(ctx); ctx.clearRect(0, 0, this.pw, this.ph);
    if (is3D(sim)) this._drawBed3D(ctx, sim, view === 'liquid' ? 1 : 0.2); else this._drawBed(ctx, sim, view === 'liquid' ? 1 : 0.2);
    if (view === 'liquid') { if (is3D(sim)) this._drawGrounds3D(ctx, sim); else this._drawGrounds(ctx, sim); }
    if (view === 'liquid') this._drawFroth(ctx, sim);
    if (view === 'liquid') this._drawStream(ctx, sim);
    if (sim.stirLeft > 0) this._drawSpoon(ctx, sim);
    this._pixels(ctx); ctx.drawImage(this.staticFg, 0, 0);
    if (is3D(sim) && sim.swirlLeft > 0) this._drawSwirl(ctx, sim);
    if (is3D(sim)) this._drawTopView(ctx, sim);
    this._drawKettle(ctx, sim.kx, sim.ky, sim.spoutAngle);
    if (sim.ky > sim.kyIn) this._drawHighPour(ctx, sim);
    this._pixels(ctx);
  }

  /** A spoon stirring the bed, back and forth across it about once a second, down to where it reaches. */
  _drawSpoon(ctx: CanvasRenderingContext2D, sim: AnySim): void {
    const { scene } = this, cone = scene.cone;
    const top = scene.bedTop(), r = scene.coneRadius(top), ph = 2 * Math.PI * sim.time;
    const x = cone.cx + 0.55 * r * Math.sin(ph), lean = 5 * MM * Math.cos(ph);
    const yBowl = top - sim.stirDepth + 2.5 * MM, yEnd = cone.yTop + 40 * MM;
    ctx.save();
    this._metres(ctx);
    ctx.lineCap = 'round';
    ctx.strokeStyle = '#8f877b'; ctx.lineWidth = 2.2 * MM;
    ctx.beginPath(); ctx.moveTo(x + lean, yEnd); ctx.lineTo(x, yBowl + 3 * MM); ctx.stroke();
    ctx.strokeStyle = 'rgba(250, 246, 238, 0.55)'; ctx.lineWidth = 0.6 * MM;
    ctx.beginPath(); ctx.moveTo(x + lean - 0.5 * MM, yEnd); ctx.lineTo(x - 0.5 * MM, yBowl + 3 * MM); ctx.stroke();
    ctx.fillStyle = '#9b9387';
    ctx.beginPath(); ctx.ellipse(x, yBowl, 3 * MM, 4.5 * MM, 0, 0, 2 * Math.PI); ctx.fill();
    ctx.restore();
  }

  /** An arrow going round the dripper's rim with the hand that swirls it. */
  _drawSwirl(ctx: CanvasRenderingContext2D, sim: Sim3D): void {
    const cone = this.scene.cone;
    const ease = Math.max(0, Math.min(1, sim.swirlOn / 0.5, sim.swirlLeft / 0.5));
    const cx = cone.cx, cy = cone.yTop + 6 * MM, rx = cone.rTop + 8 * MM, ry = 5 * MM, a = sim.swirlAngle;
    ctx.save();
    this._metres(ctx);
    ctx.globalAlpha = ease;
    ctx.strokeStyle = 'rgba(70, 52, 34, 0.55)'; ctx.fillStyle = 'rgba(70, 52, 34, 0.55)';
    ctx.lineWidth = 0.8 * MM; ctx.lineCap = 'round';
    // The head, pointing the way the hand is going; the line runs up to its base.
    const hx = cx + rx * Math.cos(a), hy = cy + ry * Math.sin(a);
    let tx = -rx * Math.sin(a), ty = ry * Math.cos(a);
    const tl = Math.hypot(tx, ty) || 1; tx /= tl; ty /= tl;
    const L = 3.2 * MM, W = 1.6 * MM;
    ctx.beginPath(); ctx.ellipse(cx, cy, rx, ry, 0, a - 4.2, a - 0.8 * L / tl); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(hx, hy);
    ctx.lineTo(hx - L * tx - W * ty, hy - L * ty + W * tx);
    ctx.lineTo(hx - L * tx + W * ty, hy - L * ty - W * tx);
    ctx.closePath(); ctx.fill();
    ctx.restore();
  }

  /**
   * The 3D model seen from above, in the corner: what lies on top in every column of cells
   * (dry or wet grounds, or the water standing on them), where the stream is, and the line
   * the main picture cuts along. A stream in front of or behind that cut is not in the main
   * picture, so it is drawn there faintly, down to the surface it lands on.
   */
  _drawTopView(ctx: CanvasRenderingContext2D, sim: Sim3D): void {
    const { scene, S, ph } = this;
    const { nx, nz, sy, sz, h, ih, theta, wet, gMax, bedCell, px, py, pz, pm, pc } = sim;
    const cone = scene.cone, n2 = nx * nz;
    if (!this.topM || !this.topC || !this.topBed || !this.topWet || !this.topImg || !this.topData || this.topM.length !== n2) {
      this.topM = new Float32Array(n2); this.topC = new Float32Array(n2); this.topBed = new Float32Array(n2); this.topWet = new Float32Array(n2);
      this.topImg = document.createElement('canvas'); this.topImg.width = nx; this.topImg.height = nz;
      this.topData = ctx2d(this.topImg).createImageData(nx, nz);
    }
    const M = this.topM, Cs = this.topC, B = this.topBed, Wt = this.topWet, topImg = this.topImg, topData = this.topData;
    M.fill(0); Cs.fill(0);
    // Water standing above the grounds, by column.
    for (let p = 0; p < sim.n; p++) {
      const i = (px[p] * ih) | 0, j = (py[p] * ih) | 0, k = (pz[p] * ih) | 0;
      if (bedCell[i + j * sy + k * sz]) continue;
      const a = i + k * nx;
      M[a] += pm[p]; Cs[a] += pm[p] * pc[p];
    }
    const yFloor = sim.oy + sim.jLow * h, toDepth = 1 / (sim.rho * h * h);
    const data = topData.data, bedTop = scene.bedTop();
    for (let k = 0; k < nz; k++) for (let i = 0; i < nx; i++) {
      const a = i + k * nx, o = a * 4, col = i + k * sz;
      let t = 0, top = -1, ck = 0;
      for (let j = sim.jLow; j <= sim.jBedTop + 2 && j < sim.ny; j++) {
        const c = col + j * sy;
        if (gMax[c] > 0 && theta[c] > 0.02) { t += Math.min(1, theta[c]); top = c; if (sim.crack[c] > ck) ck = sim.crack[c]; }
      }
      const x = (i + 0.5) * h - sim.xoff, z = (k + 0.5) * h - sim.zoff, r = Math.sqrt(x * x + z * z);
      const wall = cone.yOut + Math.max(0, r - cone.rOut) / cone.tan; // height of the paper at this radius
      const yb = top >= 0 ? Math.max(yFloor + t * h, wall) : wall;
      B[a] = yb; Wt[a] = top >= 0 ? Math.min(1, wet[top]) : 0;
      const d = M[a] * toDepth;
      if (top < 0 && !(d > 0.2e-3) || r > cone.rTop) { data[o + 3] = 0; continue; }
      let R = 250, G = 246, Bl = 238; // paper
      if (top >= 0) {
        const w = Wt[a], shade = 1 - 0.3 * Math.min(1, Math.max(0, (bedTop - yb) / 0.015));
        R = (154 + (52 - 154) * w) * shade; G = (113 + (28 - 113) * w) * shade; Bl = (73 + (15 - 73) * w) * shade;
      }
      if (d > 0) {
        const s = Math.min(1, (Cs[a] / M[a]) / 0.012), al = 1 - Math.exp(-d / 0.004);
        R += (120 + (74 - 120) * s - R) * al; G += (180 + (40 - 180) * s - G) * al; Bl += (230 + (20 - 230) * s - Bl) * al;
      }
      // Froth from the bloom, patchy as it is on a real one.
      const ft = sim.froth[i + k * sim.sy];
      if (ft > 0.05e-3) {
        const hsh = (((a + 1) * 2654435761) >>> 0) / 4294967296, al = (1 - Math.exp(-ft / 1e-3)) * (0.55 + 0.45 * hsh);
        R += (236 - R) * al; G += (220 - G) * al; Bl += (192 - Bl) * al;
      }
      // Where the gas has cracked the bed, it breaks through the top dark.
      if (ck > 0.05) {
        let x = Math.imul(a + 7, 0x9e3779b1); x ^= x >>> 15; x = Math.imul(x, 0x85ebca77); x ^= x >>> 13;
        const hsh = (x >>> 0) / 4294967296, al = Math.min(1, 2.5 * ck) * (hsh < 0.5 ? 0.85 : 0.3);
        R += (40 - R) * al; G += (24 - G) * al; Bl += (14 - Bl) * al;
      }
      data[o] = R; data[o + 1] = G; data[o + 2] = Bl; data[o + 3] = 255;
    }
    ctx2d(topImg).putImageData(topData, 0, 0);

    // A stream off the cut, faintly, in the main picture.
    if (sim.pouring && sim.flow > 0 && Math.abs(sim.kz) > 0.75 * h) {
      const i = Math.min(nx - 1, Math.max(0, ((sim.kx - sim.ox) * ih) | 0)), k = Math.min(nz - 1, Math.max(0, ((sim.kz - sim.oz) * ih) | 0));
      const a = i + k * nx, yEnd = B[a] + M[a] * toDepth;
      const x = sim.kx * S, y0 = Math.max(0, ph - sim.kyIn * S), y1 = ph - yEnd * S;
      const w = Math.max(1.5, 2 * sim.streamR * S * 0.8);
      ctx.fillStyle = 'rgba(96, 170, 228, 0.3)';
      if (y1 > y0) ctx.fillRect(x - w / 2, y0, w, y1 - y0);
    }

    // The inset: the pool from above, in a small card under the clock.
    const Rv = 0.046, rad = 15 * MM * S, cx = 23 * MM * S, cy = 72 * MM * S, k = rad / Rv;
    const pad = 5 * MM * S, cw = rad * 2 + pad * 2, ch = cw, x0 = cx - cw / 2, y0 = cy - ch / 2;
    ctx.save();
    ctx.shadowColor = 'rgba(60, 40, 20, 0.16)'; ctx.shadowBlur = 10 * MM * S; ctx.shadowOffsetY = 3 * MM * S;
    ctx.beginPath(); ctx.roundRect(x0, y0, cw, ch, 4 * MM * S);
    ctx.fillStyle = '#fffdf8'; ctx.fill();
    ctx.shadowColor = 'transparent';
    ctx.lineWidth = Math.max(1, 0.22 * MM * S); ctx.strokeStyle = 'rgba(60, 40, 20, 0.10)'; ctx.stroke();
    ctx.fillStyle = 'rgba(126, 114, 96, 0.95)';
    ctx.font = `${Math.max(7, Math.round(2.6 * MM * S))}px ui-sans-serif, system-ui, sans-serif`;
    ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    ctx.fillText('FROM ABOVE', x0 + 1.5 * MM * S, y0 - 2 * MM * S);

    ctx.save();
    ctx.beginPath(); ctx.arc(cx, cy, rad, 0, 2 * Math.PI);
    ctx.fillStyle = '#faf6ee'; ctx.fill();
    ctx.save(); ctx.clip();
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(topImg, cx - sim.xoff * k, cy - sim.zoff * k, nx * h * k, nz * h * k);
    // The cut the main picture is made along.
    ctx.setLineDash([3 * MM * S * 0.5, 2 * MM * S * 0.5]);
    ctx.lineWidth = Math.max(1, 0.3 * MM * S); ctx.strokeStyle = 'rgba(40, 30, 22, 0.45)';
    ctx.beginPath(); ctx.moveTo(cx - rad, cy); ctx.lineTo(cx + rad, cy); ctx.stroke();
    ctx.setLineDash([]);
    if (sim.pouring && sim.flow > 0) {
      ctx.beginPath(); ctx.arc(cx + (sim.kx - sim.x0) * k, cy + sim.kz * k, Math.max(2.5, 1.1 * MM * S), 0, 2 * Math.PI);
      ctx.fillStyle = '#60aae4'; ctx.fill();
      ctx.lineWidth = Math.max(1, 0.35 * MM * S); ctx.strokeStyle = '#fff'; ctx.stroke();
    }
    ctx.restore();
    ctx.beginPath(); ctx.arc(cx, cy, rad, 0, 2 * Math.PI);
    ctx.lineWidth = Math.max(1, 0.35 * MM * S); ctx.strokeStyle = 'rgba(60, 40, 20, 0.22)'; ctx.stroke();
    ctx.restore();
  }

  _drawLiquidGL(gl: WebGL2RenderingContext, sim: AnySim, view: ViewName): void {
    const n = is3D(sim) ? this._fillBuffer3D(sim) : this._fillBuffer(sim, view === 'liquid');
    // The 3D solver's cells are coarse; its picture is drawn with splats half a cell across.
    const hr = is3D(sim) ? 0.5 * sim.h : sim.h;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.buf.subarray(0, n * 6), gl.DYNAMIC_DRAW);
    const sx = 2 / this.scene.width, sy = 2 / this.scene.height;
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);

    if (view === 'particles') {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.pw, this.ph);
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.dots.p);
      gl.uniform2f(this.dots.u.uScale, sx, sy);
      gl.uniform1f(this.dots.u.uSize, Math.max(2, 0.62 * hr * this.S));
      gl.bindVertexArray(this.vao);
      gl.drawArrays(gl.POINTS, 0, n);
      gl.bindVertexArray(null);
      return;
    }

    // Pass 1: accumulate the density field at half resolution.
    const gain = this.floatTarget ? 1 : 0.07;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.viewport(0, 0, this.fw, this.fh);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.useProgram(this.splat.p);
    gl.uniform2f(this.splat.u.uScale, sx, sy);
    gl.uniform1f(this.splat.u.uGain, gain);
    gl.uniform1f(this.splat.u.uSize, 2 * 1.4 * hr * this.S * (this.fh / this.ph));
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.POINTS, 0, n);

    // Pass 2: threshold and shade.
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.pw, this.ph);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.disable(gl.BLEND);
    gl.useProgram(this.compose.p);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.fieldTex);
    gl.uniform1i(this.compose.u.uField, 0);
    const mode = view === 'speed' ? 1 : view === 'pressure' ? 2 : view === 'heat' ? 3 : 0;
    if (mode === 2) {
      const N = sim.nx * sim.ny;
      if (!this.pbuf || this.pbuf.length !== N) this.pbuf = new Float32Array(N);
      const k = sim.rho * sim.h / sim.lastDt, pb = this.pbuf, sp = sim.p;
      if (is3D(sim)) {
        const base = ((sim.nz - 1) >> 1) * sim.sz;
        for (let j = 0; j < sim.ny; j++) for (let i = 0; i < sim.nx; i++) pb[i + j * sim.nx] = sp[i + j * sim.sy + base] * k;
      } else for (let c = 0; c < N; c++) pb[c] = sp[c] * k;
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.pressTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, sim.nx, sim.ny, 0, gl.RED, gl.FLOAT, pb);
      gl.uniform1i(this.compose.u.uPress, 1);
      const gw = sim.nx * sim.h, sw = this.scene.width, sh = this.scene.height;
      gl.uniform1f(this.compose.u.uMirror, is3D(sim) ? 0 : 1);
      if (is3D(sim)) gl.uniform4f(this.compose.u.uGrid, sim.ox / sw, sw / gw, sim.oy / sh, sh / (sim.ny * sim.h));
      else gl.uniform4f(this.compose.u.uGrid, sim.x0 / sw, sw / gw, sim.xoff / gw, sh / (sim.ny * sim.h));
    }
    gl.uniform1i(this.compose.u.uMode, mode);
    gl.uniform2f(this.compose.u.uTexel, 1.5 / this.fw, 1.5 / this.fh);
    gl.uniform1f(this.compose.u.uInvGain, 1 / gain);
    gl.uniform1f(this.compose.u.uPmax, 1000);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }

  /**
   * Vertices for the liquid: x, y, solute, speed, weight, temperature. Each
   * particle is a ring around the axis, so it shows on both sides of the
   * cross-section. The stream from the spout is the exception: it is drawn
   * once, where the kettle is. Returns the vertex count.
   */
  _fillBuffer(sim: Sim, skipStream: boolean): number {
    const { px, py, pvx, pvy, pc, pm, pg, pT, pe, pjx, x0, xoff, h, ipor, ih, nx } = sim;
    const np = sim.n;
    if (this.buf.length < np * 12) this.buf = new Float32Array(Math.ceil(np * 1.5) * 12);
    const b = this.buf;
    const kArea = 1 / (sim.rho * 2 * Math.PI) / (h * h / sim.ppc);
    const kStream = 4 * sim.streamR / h / (sim.rho * Math.PI * sim.streamR * sim.streamR * 0.5 * h);
    let o = 0;
    for (let p = 0; p < np; p++) {
      const r = px[p] - xoff, vx = pvx[p], vy = pvy[p];
      // In the bed a particle is the water in the pores: lighter for the room it fills, and moving faster than the flux.
      const ip = ipor[((px[p] * ih) | 0) + ((py[p] * ih) | 0) * nx];
      const speed = Math.sqrt(vx * vx + vy * vy) * ip, temp = pT[p] * 0.01;
      if (pe[p] > 0) {
        // In the section the liquid pass draws the stream as one thread; the other views keep the particles.
        if (skipStream) continue;
        b[o] = x0 + pjx[p]; b[o + 1] = py[p]; b[o + 2] = pc[p]; b[o + 3] = speed; b[o + 4] = Math.min(4.5, pm[p] * kStream); b[o + 5] = temp;
        o += 6;
        continue;
      }
      const wgt = Math.min(3, pm[p] * ip * kArea / (r > 0.5 * h ? r : 0.5 * h));
      // Water carrying grounds looks muddy, much as strong coffee does.
      const tint = pc[p] + 0.15 * pg[p] / pm[p];
      b[o] = x0 + r; b[o + 1] = py[p]; b[o + 2] = tint; b[o + 3] = speed; b[o + 4] = wgt; b[o + 5] = temp;
      b[o + 6] = x0 - r; b[o + 7] = py[p]; b[o + 8] = tint; b[o + 9] = speed; b[o + 10] = wgt; b[o + 11] = temp;
      o += 12;
    }
    return o / 6;
  }

  /**
   * The same for the 3D solver. The picture is a cut through the middle of the
   * dripper, so only the water within a thin slab around that plane is drawn,
   * each particle once. The coffee in the server is one pool there, not
   * particles: it is drawn as a block of them up to its level, and the drops
   * falling into it as they are.
   */
  _fillBuffer3D(sim: Sim3D): number {
    const { px, py, pz, pvx, pvy, pvz, pc, pm, pg, pT, ox, oy, zoff, h, ipor, ih, sy, sz } = sim;
    const np = sim.n, sv = this.scene.server;
    const D = 1.5 * h, half = 0.5 * D, hr = 0.5 * h, lat = 0.5 * hr;
    const level = sim.serverLevel();
    const cols = Math.ceil((sv.x1 - sv.x0) / lat), rows = Math.max(0, Math.ceil((level - sv.floor) / lat));
    const need = (np + cols * rows + sim.nDrips) * 6;
    if (this.buf.length < need) this.buf = new Float32Array(Math.ceil(need * 1.3));
    const b = this.buf;
    // A slab this thick holds ppc·D/h particles over each cell of the picture; four splats of weight 1 per hr² read as full.
    const k = 4 * h * h * h / (sim.ppc * D * hr * hr) / sim.targetMass();
    let o = 0;
    for (let p = 0; p < np; p++) {
      const z = pz[p] - zoff;
      if (z > half || z < -half) continue;
      const vx = pvx[p], vy = pvy[p], vz = pvz[p];
      const ip = ipor[((px[p] * ih) | 0) + ((py[p] * ih) | 0) * sy + ((pz[p] * ih) | 0) * sz];
      b[o] = ox + px[p]; b[o + 1] = oy + py[p]; b[o + 2] = pc[p] + 0.15 * pg[p] / pm[p];
      b[o + 3] = Math.sqrt(vx * vx + vy * vy + vz * vz) * ip; b[o + 4] = Math.min(3, pm[p] * ip * k); b[o + 5] = pT[p] * 0.01;
      o += 6;
    }
    for (let d = 0; d < sim.nDrips; d++) {
      b[o] = sim.dx[d]; b[o + 1] = sim.dy[d]; b[o + 2] = sim.dc[d]; b[o + 3] = Math.abs(sim.dvy[d]); b[o + 4] = Math.min(3, sim.dm[d] * k); b[o + 5] = sim.dT[d] * 0.01;
      o += 6;
    }
    if (rows > 0) {
      const s = sim.server, tds = s.mass > 0 ? s.solute / s.mass : 0, temp = s.mass > 0 ? s.heat / (s.mass * sim.cw) * 0.01 : 0;
      for (let r = 0; r < rows; r++) {
        const y = level - (r + 0.5) * lat;
        if (y < sv.floor) break;
        for (let c = 0; c < cols; c++) {
          b[o] = sv.x0 + (c + 0.5) * lat; b[o + 1] = y; b[o + 2] = tds; b[o + 3] = 0; b[o + 4] = 1; b[o + 5] = temp;
          o += 6;
        }
      }
    }
    return o / 6;
  }

  /** No WebGL2: plain dots tinted by concentration. */
  _drawLiquid2D(sim: AnySim): void {
    const ctx = this.g2, S = this.S, ph = this.ph;
    if (!ctx) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.pw, this.ph);
    const n = is3D(sim) ? this._fillBuffer3D(sim) : this._fillBuffer(sim, false), b = this.buf;
    const r0 = Math.max(1.5, 0.42 * (is3D(sim) ? 0.5 * sim.h : sim.h) * S);
    for (let v = 0, o = 0; v < n; v++, o += 6) {
      const t = 1 - Math.exp(-b[o + 2] / 0.010);
      ctx.fillStyle = t < 0.2 ? 'rgba(90,160,215,0.8)' : t < 0.6 ? 'rgba(170,100,40,0.9)' : 'rgba(60,28,12,0.95)';
      const r = r0 * Math.sqrt(Math.min(2, Math.max(0.5, b[o + 4])));
      ctx.fillRect(b[o] * S - r, ph - b[o + 1] * S - r, 2 * r, 2 * r);
    }
  }
}

export { Renderer };
