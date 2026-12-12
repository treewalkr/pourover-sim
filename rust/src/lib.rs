//! Hot loops of the 3D solver (src/sim3d.ts), compiled to WebAssembly.
//!
//! Every array lives in memory the page owns; each call gets byte offsets into it.
//! The arithmetic follows the JavaScript it replaces step for step, in f64, storing
//! to f32 where the arrays are f32, so both paths give the same numbers bit for bit.
#![allow(clippy::too_many_arguments, clippy::missing_safety_doc)]

type F32 = *mut f32;
type F64 = *mut f64;
type I32 = *mut i32;
type U8 = *mut u8;

macro_rules! r { ($a:expr, $i:expr) => { *$a.add($i as usize) }; }

#[inline(always)]
unsafe fn add64(a: F64, i: i32, v: f64) { *a.add(i as usize) += v; }

/// Add a particle's value (with its gradient, per cell) to the eight grid points around it.
#[inline(always)]
unsafe fn splat(a: F64, ma: F64, b: i32, sy: i32, sz: i32, tx: f64, ty: f64, tz: f64, m: f64, val: f64, gx: f64, gy: f64, gz: f64) {
    let x0 = -tx * gx; let x1 = x0 + gx; let y0 = -ty * gy; let y1 = y0 + gy; let z0 = -tz * gz; let z1 = z0 + gz;
    let sx = 1.0 - tx; let s2 = 1.0 - ty; let m0 = m * (1.0 - tz); let m1 = m * tz;
    let mut w = m0 * sx * s2; add64(a, b, w * (val + x0 + y0 + z0)); add64(ma, b, w);
    w = m0 * tx * s2; add64(a, b + 1, w * (val + x1 + y0 + z0)); add64(ma, b + 1, w);
    w = m0 * sx * ty; add64(a, b + sy, w * (val + x0 + y1 + z0)); add64(ma, b + sy, w);
    w = m0 * tx * ty; add64(a, b + sy + 1, w * (val + x1 + y1 + z0)); add64(ma, b + sy + 1, w);
    let c = b + sz;
    w = m1 * sx * s2; add64(a, c, w * (val + x0 + y0 + z1)); add64(ma, c, w);
    w = m1 * tx * s2; add64(a, c + 1, w * (val + x1 + y0 + z1)); add64(ma, c + 1, w);
    w = m1 * sx * ty; add64(a, c + sy, w * (val + x0 + y1 + z1)); add64(ma, c + sy, w);
    w = m1 * tx * ty; add64(a, c + sy + 1, w * (val + x1 + y1 + z1)); add64(ma, c + sy + 1, w);
}

/// Read a grid field at a point; returns the value and its gradient (per cell).
#[inline(always)]
unsafe fn gather(a: *const f64, b: i32, sy: i32, sz: i32, tx: f64, ty: f64, tz: f64) -> (f64, f64, f64, f64) {
    let c = b + sz;
    let a000 = r!(a, b); let a100 = r!(a, b + 1); let a010 = r!(a, b + sy); let a110 = r!(a, b + sy + 1);
    let a001 = r!(a, c); let a101 = r!(a, c + 1); let a011 = r!(a, c + sy); let a111 = r!(a, c + sy + 1);
    let sx = 1.0 - tx; let s2 = 1.0 - ty; let s3 = 1.0 - tz;
    let c00 = a000 * sx + a100 * tx; let c10 = a010 * sx + a110 * tx; let c01 = a001 * sx + a101 * tx; let c11 = a011 * sx + a111 * tx;
    let c0 = c00 * s2 + c10 * ty; let c1 = c01 * s2 + c11 * ty;
    let gx = ((a100 - a000) * s2 + (a110 - a010) * ty) * s3 + ((a101 - a001) * s2 + (a111 - a011) * ty) * tz;
    let gy = (c10 - c00) * s3 + (c11 - c01) * tz;
    let gz = c1 - c0;
    (c0 * s3 + c1 * tz, gx, gy, gz)
}

#[inline(always)]
fn sqrt(x: f64) -> f64 { x.sqrt() }

#[inline(always)]
unsafe fn gather_f32(a: *const f32, b: i32, sy: i32, sz: i32, tx: f64, ty: f64, tz: f64) -> f64 {
    let c = b + sz;
    let a000 = r!(a, b) as f64; let a100 = r!(a, b + 1) as f64; let a010 = r!(a, b + sy) as f64; let a110 = r!(a, b + sy + 1) as f64;
    let a001 = r!(a, c) as f64; let a101 = r!(a, c + 1) as f64; let a011 = r!(a, c + sy) as f64; let a111 = r!(a, c + sy + 1) as f64;
    let sx = 1.0 - tx; let s2 = 1.0 - ty; let s3 = 1.0 - tz;
    let c00 = a000 * sx + a100 * tx; let c10 = a010 * sx + a110 * tx; let c01 = a001 * sx + a101 * tx; let c11 = a011 * sx + a111 * tx;
    let c0 = c00 * s2 + c10 * ty; let c1 = c01 * s2 + c11 * ty;
    c0 * s3 + c1 * tz
}

/// Particles to grid (the loop over particles of Sim3D.particlesToGrid; the grid is cleared by the caller).
#[no_mangle]
pub unsafe extern "C" fn p2g(n: i32, ih: f64, h: f64, im: f64, sy: i32, sz: i32,
                             px: F32, py: F32, pz: F32, pvx: F32, pvy: F32, pvz: F32, cm: F32, pm: F64,
                             u: F64, v: F64, w: F64, mu: F64, mv: F64, mw: F64, cnt: I32, dens: F32, ipor: F32,
                             row_i0: I32, row_i1: I32, row_k0: I32, row_k1: I32) {
    for p in 0..n {
        let gx = r!(px, p) as f64 * ih; let gy = r!(py, p) as f64 * ih; let gz = r!(pz, p) as f64 * ih;
        let ci = gx as i32; let cj = gy as i32; let ck = gz as i32; let cc = ci + cj * sy + ck * sz;
        let m = r!(pm, p) * im;
        r!(cnt, cc) += 1;
        if ci < r!(row_i0, cj) { r!(row_i0, cj) = ci; }
        if ci > r!(row_i1, cj) { r!(row_i1, cj) = ci; }
        if ck < r!(row_k0, cj) { r!(row_k0, cj) = ck; }
        if ck > r!(row_k1, cj) { r!(row_k1, cj) = ck; }
        let fx = gx - 0.5; let fy = gy - 0.5; let fz = gz - 0.5;
        let i1 = fx as i32; let j1 = fy as i32; let k1 = fz as i32;
        let tx1 = fx - i1 as f64; let ty1 = fy - j1 as f64; let tz1 = fz - k1 as f64;
        let tx0 = gx - ci as f64; let ty0 = gy - cj as f64; let tz0 = gz - ck as f64;
        {
            let b = i1 + j1 * sy + k1 * sz; let e = b + sz; let md = m * r!(ipor, cc) as f64;
            let w00 = (1.0 - tx1) * (1.0 - ty1); let w10 = tx1 * (1.0 - ty1); let w01 = (1.0 - tx1) * ty1; let w11 = tx1 * ty1;
            let a0 = md * (1.0 - tz1); let a1 = md * tz1;
            macro_rules! d { ($i:expr, $v:expr) => { r!(dens, $i) = (r!(dens, $i) as f64 + $v) as f32; }; }
            d!(b, a0 * w00); d!(b + 1, a0 * w10); d!(b + sy, a0 * w01); d!(b + sy + 1, a0 * w11);
            d!(e, a1 * w00); d!(e + 1, a1 * w10); d!(e + sy, a1 * w01); d!(e + sy + 1, a1 * w11);
        }
        let o = 9 * p;
        let c = |t: i32| r!(cm, o + t) as f64 * h;
        splat(u, mu, ci + j1 * sy + k1 * sz, sy, sz, tx0, ty1, tz1, m, r!(pvx, p) as f64, c(0), c(1), c(2));
        splat(v, mv, i1 + cj * sy + k1 * sz, sy, sz, tx1, ty0, tz1, m, r!(pvy, p) as f64, c(3), c(4), c(5));
        splat(w, mw, i1 + j1 * sy + ck * sz, sy, sz, tx1, ty1, tz0, m, r!(pvz, p) as f64, c(6), c(7), c(8));
    }
}

/// Grid to particles (APIC). Returns the largest squared particle speed.
#[no_mangle]
pub unsafe extern "C" fn g2p(n: i32, ih: f64, sy: i32, sz: i32,
                             px: F32, py: F32, pz: F32, pvx: F32, pvy: F32, pvz: F32, cm: F32,
                             u: F64, v: F64, w: F64, ipor: F32) -> f64 {
    let mut vmax2 = 0.0f64;
    for p in 0..n {
        let gx = r!(px, p) as f64 * ih; let gy = r!(py, p) as f64 * ih; let gz = r!(pz, p) as f64 * ih;
        let ci = gx as i32; let cj = gy as i32; let ck = gz as i32;
        let fx = gx - 0.5; let fy = gy - 0.5; let fz = gz - 0.5;
        let i1 = fx as i32; let j1 = fy as i32; let k1 = fz as i32;
        let tx1 = fx - i1 as f64; let ty1 = fy - j1 as f64; let tz1 = fz - k1 as f64;
        let tx0 = gx - ci as f64; let ty0 = gy - cj as f64; let tz0 = gz - ck as f64;
        let o = 9 * p;
        let (vx, a, b, c) = gather(u, ci + j1 * sy + k1 * sz, sy, sz, tx0, ty1, tz1);
        r!(cm, o) = (a * ih) as f32; r!(cm, o + 1) = (b * ih) as f32; r!(cm, o + 2) = (c * ih) as f32;
        let (vy, a, b, c) = gather(v, i1 + cj * sy + k1 * sz, sy, sz, tx1, ty0, tz1);
        r!(cm, o + 3) = (a * ih) as f32; r!(cm, o + 4) = (b * ih) as f32; r!(cm, o + 5) = (c * ih) as f32;
        let (vz, a, b, c) = gather(w, i1 + j1 * sy + ck * sz, sy, sz, tx1, ty1, tz0);
        r!(cm, o + 6) = (a * ih) as f32; r!(cm, o + 7) = (b * ih) as f32; r!(cm, o + 8) = (c * ih) as f32;
        let vx32 = vx as f32; let vy32 = vy as f32; let vz32 = vz as f32;
        r!(pvx, p) = vx32; r!(pvy, p) = vy32; r!(pvz, p) = vz32;
        let ip = r!(ipor, ci + cj * sy + ck * sz) as f64;
        let s2 = (vx * vx + vy * vy + vz * vz) * ip * ip;
        if s2 > vmax2 { vmax2 = s2; }
    }
    vmax2
}

/// The shape of the dripper's wall, for pushing particles out of it (see Sim3D.sdf).
#[repr(C)]
pub struct Wall { ox: f64, oy: f64, oz: f64, x0: f64, r_out: f64, y_out: f64, y_top: f64, wall_t: f64, tan30: f64, cos30: f64, rc: f64, h: f64, ih: f64 }

#[inline(always)]
fn sdf(wl: &Wall, x: f64, y: f64, z: f64) -> f64 {
    let r = sqrt((x - wl.x0) * (x - wl.x0) + z * z);
    let din = (wl.r_out + (y - wl.y_out) * wl.tan30 - r) * wl.cos30;
    let mut d = if din > -wl.wall_t - din { din } else { -wl.wall_t - din };
    if y - wl.y_top > d { d = y - wl.y_top; }
    if wl.y_out - y > d { d = wl.y_out - y; }
    d
}

#[inline(always)]
unsafe fn collide(wl: &Wall, p: i32, phi: F32, sy: i32, sz: i32, px: F32, py: F32, pz: F32, pvx: F32, pvy: F32, pvz: F32) {
    let ih = wl.ih;
    let gx = r!(px, p) as f64 * ih; let gy = r!(py, p) as f64 * ih; let gz = r!(pz, p) as f64 * ih;
    let i = gx as i32; let j = gy as i32; let k = gz as i32;
    if gather_f32(phi, i + j * sy + k * sz, sy, sz, gx - i as f64, gy - j as f64, gz - k as f64) >= wl.rc { return; }
    let x = wl.ox + r!(px, p) as f64; let y = wl.oy + r!(py, p) as f64; let z = wl.oz + r!(pz, p) as f64;
    let f = sdf(wl, x, y, z);
    if f >= wl.rc { return; }
    let e = 0.25 * wl.h;
    let mut nx = sdf(wl, x + e, y, z) - sdf(wl, x - e, y, z);
    let mut ny = sdf(wl, x, y + e, z) - sdf(wl, x, y - e, z);
    let mut nz = sdf(wl, x, y, z + e) - sdf(wl, x, y, z - e);
    let len = sqrt(nx * nx + ny * ny + nz * nz);
    if len < 1e-12 { return; }
    nx /= len; ny /= len; nz /= len;
    let push = wl.rc - f;
    r!(px, p) = (r!(px, p) as f64 + nx * push) as f32;
    r!(py, p) = (r!(py, p) as f64 + ny * push) as f32;
    r!(pz, p) = (r!(pz, p) as f64 + nz * push) as f32;
    let vx = r!(pvx, p) as f64; let vy = r!(pvy, p) as f64; let vz = r!(pvz, p) as f64;
    let vn = vx * nx + vy * ny + vz * nz;
    if vn < 0.0 {
        r!(pvx, p) = (vx - vn * nx) as f32; r!(pvy, p) = (vy - vn * ny) as f32; r!(pvz, p) = (vz - vn * nz) as f32;
    }
}

/// Push every particle out of the wall; with `clamp`, also keep it `lo` inside the grid.
#[no_mangle]
pub unsafe extern "C" fn collide_all(wl: *const Wall, n: i32, phi: F32, sy: i32, sz: i32,
                                     px: F32, py: F32, pz: F32, pvx: F32, pvy: F32, pvz: F32,
                                     clamp: i32, lo: f64, hi_x: f64, hi_y: f64, hi_z: f64) {
    let wl = &*wl;
    for p in 0..n {
        collide(wl, p, phi, sy, sz, px, py, pz, pvx, pvy, pvz);
        if clamp != 0 {
            let x = r!(px, p) as f64; if x < lo { r!(px, p) = lo as f32; } else if x > hi_x { r!(px, p) = hi_x as f32; }
            let y = r!(py, p) as f64; if y < lo { r!(py, p) = lo as f32; } else if y > hi_y { r!(py, p) = hi_y as f32; }
            let z = r!(pz, p) as f64; if z < lo { r!(pz, p) = lo as f32; } else if z > hi_z { r!(pz, p) = hi_z as f32; }
        }
    }
}

/// Counting sort of the particles by cell: fills pcell, cellStart (n_cells + 1) and sorted.
#[no_mangle]
pub unsafe extern "C" fn sort_cells(n: i32, ih: f64, sy: i32, sz: i32, n_cells: i32, px: F32, py: F32, pz: F32,
                                    pcell: I32, cell_start: I32, sorted: I32) {
    for c in 0..=n_cells { r!(cell_start, c) = 0; }
    for p in 0..n {
        let c = (r!(px, p) as f64 * ih) as i32 + (r!(py, p) as f64 * ih) as i32 * sy + (r!(pz, p) as f64 * ih) as i32 * sz;
        r!(pcell, p) = c;
        r!(cell_start, c) += 1;
    }
    let mut acc = 0;
    for c in 0..n_cells { acc += r!(cell_start, c); r!(cell_start, c) = acc; }
    r!(cell_start, n_cells) = acc;
    for p in 0..n { let c = r!(pcell, p); r!(cell_start, c) -= 1; r!(sorted, r!(cell_start, c)) = p; }
}

#[no_mangle]
pub unsafe extern "C" fn permute32(n: i32, stride: i32, sorted: I32, src: *const u32, dst: *mut u32) {
    if stride == 1 {
        for a in 0..n { r!(dst, a) = r!(src, r!(sorted, a)); }
    } else {
        for a in 0..n { let o = a * stride; let q = r!(sorted, a) * stride; for t in 0..stride { r!(dst, o + t) = r!(src, q + t); } }
    }
}

#[no_mangle]
pub unsafe extern "C" fn permute64(n: i32, sorted: I32, src: *const u64, dst: *mut u64) {
    for a in 0..n { r!(dst, a) = r!(src, r!(sorted, a)); }
}

/// Relax overlapping pairs apart and mix solute, fines and heat between them (the pair loop of Sim3D.separate).
/// Each pair is met once: the rest of the particle's own cell, then the 13 cells "ahead" of it.
#[no_mangle]
pub unsafe extern "C" fn relax(n: i32, sy: i32, sz: i32, cell: I32, cell_start: I32,
                               px: F32, py: F32, pz: F32, pm: F64, ps: F32, pc: F32, pf: F32, pt: F64, pg: F64, pga: F64,
                               k_mix: f64, k_mix_t: f64, cw: f64, c_coffee: f64) {
    let ahead = [1, sy - 1, sy, sy + 1, sz - sy - 1, sz - sy, sz - sy + 1, sz - 1, sz, sz + 1, sz + sy - 1, sz + sy, sz + sy + 1];
    for p in 0..n {
        let mp = r!(pm, p);
        if !(mp > 0.0) { continue; }
        let c = r!(cell, p); let sp = r!(ps, p) as f64;
        let mut x = r!(px, p) as f64; let mut y = r!(py, p) as f64; let mut z = r!(pz, p) as f64;
        for t in 0..14 {
            let (mut m, end) = if t == 0 { (p + 1, r!(cell_start, c + 1)) } else { let cc = c + ahead[t - 1]; (r!(cell_start, cc), r!(cell_start, cc + 1)) };
            while m < end {
                let dx = r!(px, m) as f64 - x; let dy = r!(py, m) as f64 - y; let dz = r!(pz, m) as f64 - z;
                let d2 = dx * dx + dy * dy + dz * dz;
                let dm = sp + r!(ps, m) as f64;
                if !(d2 < dm * dm) || d2 == 0.0 { m += 1; continue; }
                let d = sqrt(d2);
                let mm = r!(pm, m); let inv = 1.0 / (mp + mm);
                let sft = (dm - d) / d;
                let fp = sft * mm * inv; let fm = sft * mp * inv;
                x -= dx * fp; y -= dy * fp; z -= dz * fp;
                r!(px, m) = (r!(px, m) as f64 + dx * fm) as f32;
                r!(py, m) = (r!(py, m) as f64 + dy * fm) as f32;
                r!(pz, m) = (r!(pz, m) as f64 + dz * fm) as f32;
                let flux = 2.0 * k_mix * mp * mm * inv * (r!(pc, m) as f64 - r!(pc, p) as f64);
                r!(pc, p) = (r!(pc, p) as f64 + flux / mp) as f32; r!(pc, m) = (r!(pc, m) as f64 - flux / mm) as f32;
                let dust = 2.0 * k_mix * mp * mm * inv * (r!(pf, m) as f64 - r!(pf, p) as f64);
                r!(pf, p) = (r!(pf, p) as f64 + dust / mp) as f32; r!(pf, m) = (r!(pf, m) as f64 - dust / mm) as f32;
                let heat = 2.0 * k_mix_t * mp * mm * inv * (r!(pt, m) - r!(pt, p));
                if r!(pg, p) > 0.0 || r!(pg, m) > 0.0 {
                    let q = heat * cw;
                    r!(pt, p) += q / (mp * cw + r!(pg, p) * c_coffee + r!(pga, p) * cw);
                    r!(pt, m) -= q / (mm * cw + r!(pg, m) * c_coffee + r!(pga, m) * cw);
                } else { r!(pt, p) += heat / mp; r!(pt, m) -= heat / mm; }
                m += 1;
            }
        }
        r!(px, p) = x as f32; r!(py, p) = y as f32; r!(pz, p) = z as f32;
    }
}

/// Carry face velocities two cells past the liquid (Sim3D.extrapolate).
#[no_mangle]
pub unsafe extern "C" fn extrapolate(a: F64, valid: U8, sy: i32, sz: i32, row_i0: I32, row_i1: I32, row_k0: I32, row_k1: I32, j0: i32, j1: i32) {
    for l in 1u8..=2 {
        for j in j0..=j1 {
            let i0 = r!(row_i0, j); let i1 = r!(row_i1, j) + 1; let k1 = r!(row_k1, j) + 1;
            for k in r!(row_k0, j)..=k1 {
                let mut c = i0 + j * sy + k * sz;
                for _ in i0..=i1 {
                    if r!(valid, c) == 0 {
                        let mut sum = 0.0f64; let mut cnt = 0i32;
                        for o in [-1, 1, -sy, sy, -sz, sz] {
                            let m = r!(valid, c + o);
                            if m != 0 && m <= l { sum += r!(a, c + o); cnt += 1; }
                        }
                        if cnt != 0 { r!(a, c) = sum / cnt as f64; r!(valid, c) = l + 1; }
                    }
                    c += 1;
                }
            }
        }
    }
    for j in j0..=j1 {
        let i0 = r!(row_i0, j); let i1 = r!(row_i1, j) + 1; let k1 = r!(row_k1, j) + 1;
        for k in r!(row_k0, j)..=k1 {
            let mut c = i0 + j * sy + k * sz;
            for _ in i0..=i1 { if r!(valid, c) == 0 { r!(a, c) = 0.0; } c += 1; }
        }
    }
}

/// The pressure solve's arrays (Sim3D.sv), as byte offsets.
#[repr(C)]
pub struct Solver {
    d: F64, ax: F64, ay: F64, az: F64, axl: F64, ayd: F64, azb: F64,
    r: F64, z: F64, s: F64, q: F64, x: F64, pre: F64,
    pl: F64, pd: F64, pb: F64, pr: F64, pu: F64, pf: F64,
    il: I32, ir: I32, id: I32, iu: I32, ib: I32, if_: I32,
}

#[inline(always)]
unsafe fn precondition(v: &Solver, nf: i32) -> f64 {
    r!(v.q, nf) = 0.0; r!(v.z, nf) = 0.0;
    for n in 0..nf {
        r!(v.q, n) = (r!(v.r, n) - r!(v.pl, n) * r!(v.q, r!(v.il, n)) - r!(v.pd, n) * r!(v.q, r!(v.id, n)) - r!(v.pb, n) * r!(v.q, r!(v.ib, n))) * r!(v.pre, n);
    }
    let mut dot = 0.0;
    let mut n = nf - 1;
    while n >= 0 {
        let t = (r!(v.q, n) - r!(v.pr, n) * r!(v.z, r!(v.ir, n)) - r!(v.pu, n) * r!(v.z, r!(v.iu, n)) - r!(v.pf, n) * r!(v.z, r!(v.if_, n))) * r!(v.pre, n);
        r!(v.z, n) = t;
        dot += t * r!(v.r, n);
        n -= 1;
    }
    dot
}

#[inline(always)]
unsafe fn apply(v: &Solver, a: F64, n: i32) -> f64 {
    r!(v.d, n) * r!(a, n) + r!(v.ax, n) * r!(a, r!(v.ir, n)) + r!(v.axl, n) * r!(a, r!(v.il, n)) + r!(v.ay, n) * r!(a, r!(v.iu, n))
        + r!(v.ayd, n) * r!(a, r!(v.id, n)) + r!(v.az, n) * r!(a, r!(v.if_, n)) + r!(v.azb, n) * r!(a, r!(v.ib, n))
}

/// MIC(0)-preconditioned conjugate gradients on the assembled system (the solve in Sim3D.project).
/// Returns the iterations taken.
#[no_mangle]
pub unsafe extern "C" fn pcg(v: *const Solver, nf: i32, max_iter: i32, tol: f64) -> i32 {
    let v = &*v;
    let tau = 0.97; let sigma = 0.25;
    for n in 0..nf {
        let l = r!(v.il, n); let dn = r!(v.id, n); let bk = r!(v.ib, n);
        let al = r!(v.axl, n) * r!(v.pre, l); let ad = r!(v.ayd, n) * r!(v.pre, dn); let ab = r!(v.azb, n) * r!(v.pre, bk);
        let mut e = r!(v.d, n) - al * al - ad * ad - ab * ab
            - tau * (al * (r!(v.ay, l) + r!(v.az, l)) * r!(v.pre, l) + ad * (r!(v.ax, dn) + r!(v.az, dn)) * r!(v.pre, dn) + ab * (r!(v.ax, bk) + r!(v.ay, bk)) * r!(v.pre, bk));
        if e < sigma * r!(v.d, n) { e = r!(v.d, n); }
        let pi = 1.0 / sqrt(e);
        r!(v.pre, n) = pi;
        r!(v.pl, n) = al; r!(v.pd, n) = ad; r!(v.pb, n) = ab;
        r!(v.pr, n) = r!(v.ax, n) * pi; r!(v.pu, n) = r!(v.ay, n) * pi; r!(v.pf, n) = r!(v.az, n) * pi;
    }
    let mut rmax = 0.0f64;
    for n in 0..nf {
        let res = r!(v.r, n) - apply(v, v.x, n);
        r!(v.r, n) = res;
        let m = if res < 0.0 { -res } else { res };
        if m > rmax { rmax = m; }
    }
    if !(rmax > tol) { return 0; }
    let mut sigma_n = precondition(v, nf);
    for n in 0..nf { r!(v.s, n) = r!(v.z, n); }
    let mut it = 0;
    while it < max_iter {
        let mut s_as = 0.0;
        for n in 0..nf {
            let a = apply(v, v.s, n);
            r!(v.z, n) = a;
            s_as += a * r!(v.s, n);
        }
        if !(s_as > 0.0) { break; }
        let al = sigma_n / s_as;
        rmax = 0.0;
        for n in 0..nf {
            r!(v.x, n) += al * r!(v.s, n);
            let res = r!(v.r, n) - al * r!(v.z, n);
            r!(v.r, n) = res;
            let m = if res < 0.0 { -res } else { res };
            if m > rmax { rmax = m; }
        }
        r!(v.z, nf) = 0.0;
        if rmax <= tol { it += 1; break; }
        let sigma_new = precondition(v, nf);
        let beta = sigma_new / sigma_n;
        for n in 0..nf { r!(v.s, n) = r!(v.z, n) + beta * r!(v.s, n); }
        sigma_n = sigma_new;
        it += 1;
    }
    it
}

/// The moving part of Sim3D.advect: each particle goes with its velocity (in sub-steps when it is fast,
/// pushed out of the wall after each), and leaves its speed before the move (`v0`) and how much
/// faster than the grid flux it travels in the pores (`ip`) for the brewing chemistry that follows.
#[no_mangle]
pub unsafe extern "C" fn advect_move(wl: *const Wall, n: i32, dt: f64, max_move: f64, sy: i32, sz: i32,
                                     lo: f64, hi_x: f64, hi_y: f64, hi_z: f64, phi: F32, ipor: F32,
                                     px: F32, py: F32, pz: F32, pvx: F32, pvy: F32, pvz: F32, v0: F64, pip: F32) {
    let wl = &*wl; let ih = wl.ih;
    for p in 0..n {
        let ipf = r!(ipor, (r!(px, p) as f64 * ih) as i32 + (r!(py, p) as f64 * ih) as i32 * sy + (r!(pz, p) as f64 * ih) as i32 * sz);
        let ip = ipf as f64;
        let vx = r!(pvx, p) as f64; let vy = r!(pvy, p) as f64; let vz = r!(pvz, p) as f64;
        let vmag = sqrt(vx * vx + vy * vy + vz * vz);
        r!(v0, p) = vmag; r!(pip, p) = ipf;
        let dist = vmag * ip * dt;
        if dist > max_move {
            let q = (dist / max_move).ceil();
            let ns = if q < 8.0 { q } else { 8.0 };
            let sdt = dt / ns * ip;
            let mut k = 0.0;
            while k < ns {
                r!(px, p) = (r!(px, p) as f64 + r!(pvx, p) as f64 * sdt) as f32;
                r!(py, p) = (r!(py, p) as f64 + r!(pvy, p) as f64 * sdt) as f32;
                r!(pz, p) = (r!(pz, p) as f64 + r!(pvz, p) as f64 * sdt) as f32;
                let x = r!(px, p) as f64; let y = r!(py, p) as f64; let z = r!(pz, p) as f64;
                if !(x > lo && x < hi_x && y > lo && y < hi_y && z > lo && z < hi_z) { break; }
                collide(wl, p, phi, sy, sz, px, py, pz, pvx, pvy, pvz);
                k += 1.0;
            }
        } else {
            r!(px, p) = (r!(px, p) as f64 + vx * ip * dt) as f32;
            r!(py, p) = (r!(py, p) as f64 + vy * ip * dt) as f32;
            r!(pz, p) = (r!(pz, p) as f64 + vz * ip * dt) as f32;
        }
    }
}
