//! Rayon-backed numeric kernels for the Novartis survival ranking pipeline.
//!
//! Loaded from Python via `ctypes` (`src/novartis/native.py`). Operates exclusively on
//! numeric arrays provided by the caller; contains no competition data or credentials.
//! Build: `cargo build --release` inside `rust/novartis_rs/` (on x86_64 glibc Linux).
//!
//! Threading model:
//! - `nb_set_threads(n)` sets the thread count used by `run_par` in the current process.
//! - With `n <= 1` the closure runs inline on the calling thread (zero pool overhead and
//!   safe for multiprocessing workers configured with 1 thread each).
//! - With `n > 1` closures run on a Rayon `ThreadPool` cached in thread-local storage keyed
//!   by `(process_id, n)`, so processes created via `fork` or `spawn` never share or reuse
//!   inherited pool threads from another PID.
use rayon::prelude::*;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Arc;

static DEFAULT_THREADS: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    static POOLS: RefCell<HashMap<(u32, usize), Arc<rayon::ThreadPool>>> = RefCell::new(HashMap::new());
}

#[no_mangle]
pub extern "C" fn nb_version() -> u32 {
    1001
}

#[no_mangle]
pub extern "C" fn nb_set_threads(n: usize) {
    DEFAULT_THREADS.store(n.max(1), AtomicOrdering::Relaxed);
}

#[inline]
fn active_threads() -> usize {
    DEFAULT_THREADS.load(AtomicOrdering::Relaxed).max(1)
}

#[inline]
fn run_par<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let nt = active_threads();
    if nt <= 1 {
        return f();
    }
    let key = (std::process::id(), nt);
    let pool = POOLS.with(|m| {
        let mut map = m.borrow_mut();
        map.entry(key)
            .or_insert_with(|| {
                Arc::new(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(nt)
                        .build()
                        .expect("rayon pool build"),
                )
            })
            .clone()
    });
    pool.install(f)
}

#[inline(always)]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

// ---------------------------------------------------------------------------
// Pure arithmetic exp(x) for x in [-700, 0], log1p(q) for q in [0, 1] and sigmoid.
// Polynomial degrees chosen so max error vs libm is ~1e-15 relative. Using basic
// arithmetic only avoids scalar libm call overhead per pair in hot loops.
// ---------------------------------------------------------------------------
const LOG2E: f64 = 1.4426950408889634;
const LN2_HI: f64 = 0.6931471803691238;
const LN2_LO: f64 = 1.9082149292705877e-10;
const MAGIC_RND: f64 = 6755399441055744.0; // 1.5 * 2^52

#[inline(always)]
fn exp_nonpos(x_in: f64) -> f64 {
    let x = if x_in < -700.0 {
        -700.0
    } else if x_in > 0.0 {
        0.0
    } else {
        x_in
    };
    let nf = (x * LOG2E + MAGIC_RND) - MAGIC_RND; // round-to-nearest integer via magic constant
    let n = nf as i64;
    let r = (x - nf * LN2_HI) - nf * LN2_LO; // |r| <= ln(2)/2 ~ 0.3466
    // Taylor polynomial for exp(r) on [-0.35, 0.35] up to degree 12 (~1.8e-16 abs remainder).
    let mut p: f64 = 1.0 / 479001600.0; // 12!
    p = 1.0 / 39916800.0 + r * p; // 11!
    p = 1.0 / 3628800.0 + r * p; // 10!
    p = 1.0 / 362880.0 + r * p; // 9!
    p = 1.0 / 40320.0 + r * p; // 8!
    p = 1.0 / 5040.0 + r * p; // 7!
    p = 1.0 / 720.0 + r * p; // 6!
    p = 1.0 / 120.0 + r * p; // 5!
    p = 1.0 / 24.0 + r * p; // 4!
    p = 1.0 / 6.0 + r * p; // 3!
    p = 0.5 + r * p; // 2!
    p = 1.0 + r * p; // 1!
    let er = 1.0 + r * p; // 0!
    // n in [-1010, 0] -> n + 1023 in [13, 1023] (valid normal double exponent field).
    let scale = f64::from_bits(((n + 1023) as u64) << 52);
    er * scale
}

#[inline(always)]
fn ln1p_unit(q: f64) -> f64 {
    // ln(1+q) = 2 * atanh(z), z = q/(2+q) in [0, 1/3] for q in [0, 1].
    let qc = if q > 0.0 { q } else { 0.0 };
    let z = qc / (2.0 + qc);
    let w = z * z;
    let mut h: f64 = 2.0 / 27.0;
    h = 2.0 / 25.0 + w * h;
    h = 2.0 / 23.0 + w * h;
    h = 2.0 / 21.0 + w * h;
    h = 2.0 / 19.0 + w * h;
    h = 2.0 / 17.0 + w * h;
    h = 2.0 / 15.0 + w * h;
    h = 2.0 / 13.0 + w * h;
    h = 2.0 / 11.0 + w * h;
    h = 2.0 / 9.0 + w * h;
    h = 2.0 / 7.0 + w * h;
    h = 2.0 / 5.0 + w * h;
    h = 2.0 / 3.0 + w * h;
    h = 2.0 + w * h;
    z * h
}

#[inline(always)]
fn softplus(d: f64) -> f64 {
    if d > 0.0 {
        d + ln1p_unit(exp_nonpos(-d))
    } else {
        ln1p_unit(exp_nonpos(d))
    }
}

#[inline(always)]
fn sigmoid(d: f64) -> f64 {
    let q = exp_nonpos(-d.abs());
    if d >= 0.0 {
        1.0 / (1.0 + q)
    } else {
        q / (1.0 + q)
    }
}

// ---------------------------------------------------------------------------
// Harrell C (metric.py semantics):
//   finite rows = isfinite(t) & isfinite(r); event = (e != 0) as bool.
//   pair (i, j) permissible iff e_bool[i] and (t[i] < t[j] or (t[i] == t[j] and not e_bool[j]));
//   concordant if r[i] > r[j], half-credit if r[i] == r[j].
// Fenwick tree over risks O(n log n); all counts kept as exact u64 integers.
// ---------------------------------------------------------------------------
struct Fenwick {
    bit: Vec<u64>,
}

impl Fenwick {
    fn new(size: usize) -> Self {
        Self { bit: vec![0; size + 1] }
    }
    #[inline]
    fn add(&mut self, pos0: usize) {
        let mut i = pos0 + 1;
        while i < self.bit.len() {
            self.bit[i] += 1;
            i += i & i.wrapping_neg();
        }
    }
    /// Sum over positions with index strictly less than `pos0` (indices 0..pos0-1).
    #[inline]
    fn sum_lt(&self, pos0: usize) -> u64 {
        let mut i = pos0;
        let mut s = 0u64;
        while i != 0 {
            s += self.bit[i];
            i &= i - 1;
        }
        s
    }
    /// Sum over positions with index <= `pos0` (indices 0..=pos0).
    #[inline]
    fn sum_le(&self, pos0: usize) -> u64 {
        self.sum_lt(pos0 + 1)
    }
}

fn harrell_c_one(t: &[f64], e: &[f64], risk: &[f64]) -> f64 {
    let n = t.len();
    let mut idx: Vec<usize> = (0..n).filter(|&i| t[i].is_finite() && risk[i].is_finite()).collect();
    let m = idx.len();
    if m < 2 {
        return f64::NAN;
    }
    // Descending by time: all rows with strictly larger t are processed (inserted) before smaller t.
    idx.sort_unstable_by(|&a, &b| {
        t[b].partial_cmp(&t[a]).unwrap_or(Ordering::Equal)
    });
    let mut uniq_r: Vec<f64> = idx.iter().map(|&i| risk[i]).collect();
    uniq_r.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    uniq_r.dedup();
    let rk: Vec<usize> = idx.iter().map(|&i| uniq_r.partition_point(|&v| v < risk[i])).collect();

    let mut tree = Fenwick::new(uniq_r.len());
    let mut seen: u64 = 0;
    let mut pairs: u64 = 0;
    let mut points2: u64 = 0; // doubled points (2*concordant + tied_risk), integer exact

    let mut pos = 0usize;
    while pos < m {
        let t0 = t[idx[pos]];
        let mut end = pos + 1;
        while end < m && t[idx[end]] == t0 {
            end += 1;
        }
        // 1) Censored rows at this time t0 become comparable partners for events at time t0.
        for k in pos..end {
            let oi = idx[k];
            if e[oi] == 0.0 {
                tree.add(rk[k]);
                seen += 1;
            }
        }
        // 2) Events at time t0 score against (larger t) + (censored at time t0).
        for k in pos..end {
            let oi = idx[k];
            if e[oi] != 0.0 {
                let r = rk[k];
                let below = tree.sum_lt(r);
                let eq = tree.sum_le(r) - below;
                points2 += 2 * below + eq;
                pairs += seen;
            }
        }
        // 3) Events at time t0 now enter risk pool for earlier times (not for tied-time events).
        for k in pos..end {
            let oi = idx[k];
            if e[oi] != 0.0 {
                tree.add(rk[k]);
                seen += 1;
            }
        }
        pos = end;
    }
    if pairs == 0 {
        f64::NAN
    } else {
        points2 as f64 / (2.0 * pairs as f64)
    }
}

#[no_mangle]
pub unsafe extern "C" fn nb_harrell_c_batch(
    n: usize,
    models: usize,
    t: *const f64,
    e: *const f64,
    risks: *const f64,
    out: *mut f64,
) -> i32 {
    if n == 0 || models == 0 {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let ts = std::slice::from_raw_parts(t, n);
        let es = std::slice::from_raw_parts(e, n);
        let rs = std::slice::from_raw_parts(risks, n * models);
        let os = std::slice::from_raw_parts_mut(out, models);
        run_par(|| {
            if active_threads() > 1 && models >= 2 {
                os.par_iter_mut().enumerate().for_each(|(m, o)| {
                    *o = harrell_c_one(ts, es, &rs[m * n..(m + 1) * n]);
                });
            } else {
                for m in 0..models {
                    os[m] = harrell_c_one(ts, es, &rs[m * n..(m + 1) * n]);
                }
            }
        });
        0
    }))
    .unwrap_or(-9)
}

// Comparable pairs matching rankers._pairs:
// i in 0..n outer, j in 0..n inner (exact np.where row-major order); requires e[i]==1 and
// (t[i] < t[j] or (t[i] == t[j] and e[j]==0)).
// out_i / out_j capacity must be >= n*(n-1)/2 (at most one direction per unordered pair).
#[no_mangle]
pub unsafe extern "C" fn nb_build_pairs(
    n: usize,
    t: *const f64,
    e: *const f64,
    out_i: *mut u32,
    out_j: *mut u32,
) -> isize {
    if n < 2 {
        return 0;
    }
    if t.is_null() || e.is_null() || out_i.is_null() || out_j.is_null() {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let ts = std::slice::from_raw_parts(t, n);
        let es = std::slice::from_raw_parts(e, n);
        let oi = std::slice::from_raw_parts_mut(out_i, n * (n - 1) / 2);
        let oj = std::slice::from_raw_parts_mut(out_j, n * (n - 1) / 2);
        let lists: Vec<Vec<u32>> = run_par(|| {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let mut v: Vec<u32> = Vec::new();
                    if es[i] == 1.0 {
                        let ti = ts[i];
                        for j in 0..n {
                            let tj = ts[j];
                            if ti < tj || (ti == tj && es[j] == 0.0) {
                                v.push(j as u32);
                            }
                        }
                    }
                    v
                })
                .collect()
        });
        let mut pos = 0usize;
        for (i, v) in lists.iter().enumerate() {
            let len = v.len();
            if len > 0 {
                oi[pos..pos + len].fill(i as u32);
                oj[pos..pos + len].copy_from_slice(v.as_slice());
                pos += len;
            }
        }
        pos as isize
    }))
    .unwrap_or(-9)
}

// ---------------------------------------------------------------------------
// ScalePrep kernels (median fill, optional 1/99 winsorize, optional missing flags,
// optional RankGauss via precomputed SciPy norm.ppf table z_tab indexed by lidx+uidx).
// z_tab[k] = norm.ppf(clip((0.5*k + 0.5)/(n_tr + 1), 1e-4, 1 - 1e-4)) for k = 0..=2*n_tr.
// ---------------------------------------------------------------------------
fn quantile_linear(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi || hi >= sorted.len() {
        return sorted[lo.min(sorted.len() - 1)];
    }
    let f = pos - lo as f64;
    sorted[lo] * (1.0 - f) + sorted[hi] * f
}

#[repr(C)]
pub struct PrepFitArgs {
    pub n: usize,
    pub p: usize,
    pub max_op: usize, // >= 2*p; stride of rg_vals is n
    pub rank_gauss: i32,
    pub flags: i32,
    pub clip_q: i32,
    pub x: *const f64,          // n * p row-major (float64, NaN = missing)
    pub z_tab: *const f64,      // len >= 2*n + 1
    pub med: *mut f64,          // p
    pub lo: *mut f64,           // p
    pub hi: *mut f64,           // p
    pub fl: *mut u32,           // cap p (column indices in 0..p)
    pub rg_cols: *mut u32,      // cap 2*p (column indices in 0..out_p)
    pub rg_vals: *mut f64,      // cap max_op*n; row r at rg_vals[r*n .. (r+1)*n]
    pub mu: *mut f64,           // cap 2*p
    pub sd: *mut f64,           // cap 2*p
    pub info: *mut i64,         // [out_p, n_fl, n_rg]
}

#[no_mangle]
pub unsafe extern "C" fn nb_prep_fit(args: *const PrepFitArgs) -> i32 {
    if args.is_null() {
        return -1;
    }
    let a = &*args;
    if a.n == 0 || a.p == 0 || a.x.is_null() || a.z_tab.is_null() || a.info.is_null() {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let n = a.n;
        let p = a.p;
        let xs = std::slice::from_raw_parts(a.x, n * p);
        let ztab: &[f64] = std::slice::from_raw_parts(a.z_tab, 2 * n + 1);
        let m_s = std::slice::from_raw_parts_mut(a.med, p);
        let l_s = std::slice::from_raw_parts_mut(a.lo, p);
        let h_s = std::slice::from_raw_parts_mut(a.hi, p);
        let fl_s = std::slice::from_raw_parts_mut(a.fl, p);
        let max_op = a.max_op.max(2 * p);

        let stats: Vec<(f64, f64, f64, usize)> = run_par(|| {
            (0..p)
                .into_par_iter()
                .map(|j| {
                    let mut vals: Vec<f64> = Vec::with_capacity(n);
                    let mut nans = 0usize;
                    for i in 0..n {
                        let v = xs[i * p + j];
                        if v.is_nan() {
                            nans += 1;
                        } else {
                            vals.push(v);
                        }
                    }
                    vals.sort_unstable_by(|x, y| x.partial_cmp(y).unwrap_or(Ordering::Equal));
                    if vals.is_empty() {
                        (0.0, 0.0, 0.0, nans)
                    } else {
                        (
                            quantile_linear(&vals, 0.5),
                            quantile_linear(&vals, 0.01),
                            quantile_linear(&vals, 0.99),
                            nans,
                        )
                    }
                })
                .collect()
        });
        for j in 0..p {
            m_s[j] = stats[j].0;
            l_s[j] = stats[j].1;
            h_s[j] = stats[j].2;
        }
        let mut n_fl = 0usize;
        if a.flags != 0 {
            for j in 0..p {
                if (stats[j].3 as f64) / (n as f64) > 0.05 {
                    fl_s[n_fl] = j as u32;
                    n_fl += 1;
                }
            }
        }
        let out_p = p + n_fl;
        if out_p > max_op {
            return -2;
        }

        struct ColOut {
            rg: bool,
            sorted_base: Vec<f64>,
            mu: f64,
            sd: f64,
        }

        #[inline]
        fn mean_sd(vals: &[f64]) -> (f64, f64) {
            let n = vals.len() as f64;
            let mu = vals.iter().sum::<f64>() / n;
            let var = vals.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / n;
            let s = var.sqrt();
            (mu, if s > 1e-9 { s } else { 1.0 })
        }

        let clip_q = a.clip_q;
        let rank_gauss = a.rank_gauss;
        let cols: Vec<ColOut> = run_par(|| {
            (0..out_p)
                .into_par_iter()
                .map(|j| {
                    let base: Vec<f64> = if j < p {
                        (0..n)
                            .map(|i| {
                                let v = xs[i * p + j];
                                let mut z = if v.is_nan() { m_s[j] } else { v };
                                if clip_q != 0 {
                                    if z < l_s[j] {
                                        z = l_s[j];
                                    }
                                    if z > h_s[j] {
                                        z = h_s[j];
                                    }
                                }
                                if !z.is_finite() {
                                    z = 0.0;
                                }
                                z
                            })
                            .collect()
                    } else {
                        let cj = fl_s[j - p] as usize;
                        (0..n)
                            .map(|i| {
                                if xs[i * p + cj].is_nan() {
                                    1.0
                                } else {
                                    0.0
                                }
                            })
                            .collect()
                    };
                    if rank_gauss != 0 {
                        let mut sorted = base.clone();
                        sorted.sort_unstable_by(|x, y| x.partial_cmp(y).unwrap_or(Ordering::Equal));
                        let mut ucnt = 0usize;
                        for k in 0..n {
                            if k == 0 || sorted[k] != sorted[k - 1] {
                                ucnt += 1;
                            }
                        }
                        if ucnt > 10 {
                            let mut col = vec![0.0f64; n];
                            
                            for i in 0..n {
                                let xv = base[i];
                                let lidx = sorted.partition_point(|&v| v < xv);
                                let uidx = sorted.partition_point(|&v| v <= xv);
                                col[i] = ztab[lidx + uidx];
                            }
                            let (mu, sd) = mean_sd(&col);
                            return ColOut {
                                rg: true,
                                sorted_base: sorted,
                                mu,
                                sd,
                            };
                        }
                    }
                    let (mu, sd) = mean_sd(&base);
                    ColOut {
                        rg: false,
                        sorted_base: Vec::new(),
                        mu,
                        sd,
                    }
                })
                .collect()
        });

        let out_mu = std::slice::from_raw_parts_mut(a.mu, out_p);
        let out_sd = std::slice::from_raw_parts_mut(a.sd, out_p);
        let rg_cols_s = std::slice::from_raw_parts_mut(a.rg_cols, out_p);
        let mut n_rg = 0usize;
        for (j, co) in cols.iter().enumerate() {
            out_mu[j] = co.mu;
            out_sd[j] = co.sd;
            if co.rg {
                rg_cols_s[n_rg] = j as u32;
                if !a.rg_vals.is_null() {
                    let dst = std::slice::from_raw_parts_mut(a.rg_vals.add(n_rg * n), n);
                    dst.copy_from_slice(&co.sorted_base);
                }
                n_rg += 1;
            }
        }
        let info = std::slice::from_raw_parts_mut(a.info, 3);
        info[0] = out_p as i64;
        info[1] = n_fl as i64;
        info[2] = n_rg as i64;
        0
    }))
    .unwrap_or(-9)
}

#[repr(C)]
pub struct PrepTrArgs {
    pub n: usize,
    pub p: usize,
    pub out_p: usize,
    pub n_tr: usize,
    pub clip_q: i32,
    pub use_zclip: i32,
    pub zclip: f64,
    pub n_rg: usize,
    pub x: *const f64,          // n * p row-major
    pub med: *const f64,        // p
    pub lo: *const f64,         // p
    pub hi: *const f64,         // p
    pub fl: *const u32,         // n_fl entries (null allowed when out_p == p)
    pub rg_cols: *const u32,    // n_rg entries
    pub rg_vals: *const f64,    // row r at rg_vals[r * n_tr .. (r+1)*n_tr]
    pub z_tab: *const f64,      // len >= 2*n_tr + 1
    pub mu: *const f64,         // out_p
    pub sd: *const f64,         // out_p
    pub out_z: *mut f64,        // n * out_p row-major
}

#[inline]
unsafe fn transform_row_into(
    xrow: &[f64],
    orow: &mut [f64],
    p: usize,
    out_p: usize,
    n_tr: usize,
    clip_q: i32,
    use_zclip: i32,
    zclip: f64,
    n_rg: usize,
    med: &[f64],
    lo: &[f64],
    hi: &[f64],
    fl: &[u32],
    rg_cols: &[u32],
    rg_vals: &[f64],
    z_tab: &[f64],
    mu: &[f64],
    sd: &[f64],
) {
    for j in 0..p {
        let v = xrow[j];
        let mut z = if v.is_nan() { med[j] } else { v };
        if clip_q != 0 {
            if z < lo[j] {
                z = lo[j];
            }
            if z > hi[j] {
                z = hi[j];
            }
        }
        if !z.is_finite() {
            z = 0.0;
        }
        orow[j] = z;
    }
    let n_fl = out_p - p;
    for k in 0..n_fl {
        orow[p + k] = if xrow[fl[k] as usize].is_nan() { 1.0 } else { 0.0 };
    }
    for r in 0..n_rg {
        let j = rg_cols[r] as usize;
        if j < out_p {
            let vals = &rg_vals[r * n_tr..(r + 1) * n_tr];
            let xv = orow[j];
            let lidx = vals.partition_point(|&v| v < xv);
            let uidx = vals.partition_point(|&v| v <= xv);
            orow[j] = z_tab[lidx + uidx];
        }
    }
    for j in 0..out_p {
        let mut z = (orow[j] - mu[j]) / sd[j];
        if use_zclip != 0 {
            if z > zclip {
                z = zclip;
            }
            if z < -zclip {
                z = -zclip;
            }
        }
        orow[j] = if z.is_finite() { z } else { 0.0 };
    }
}

#[no_mangle]
pub unsafe extern "C" fn nb_prep_transform(args: *const PrepTrArgs) -> i32 {
    if args.is_null() {
        return -1;
    }
    let a = &*args;
    if a.n == 0 || a.out_p == 0 || a.out_p < a.p || a.x.is_null() || a.out_z.is_null() {
        return -1;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let xs = std::slice::from_raw_parts(a.x, a.n * a.p);
        let oz = std::slice::from_raw_parts_mut(a.out_z, a.n * a.out_p);
        let med = std::slice::from_raw_parts(a.med, a.p);
        let lo = std::slice::from_raw_parts(a.lo, a.p);
        let hi = std::slice::from_raw_parts(a.hi, a.p);
        let n_fl = a.out_p - a.p;
        let fl: &[u32] = if n_fl > 0 {
            std::slice::from_raw_parts(a.fl, n_fl)
        } else {
            &[]
        };
        let rg_cols: &[u32] = if a.n_rg > 0 {
            std::slice::from_raw_parts(a.rg_cols, a.n_rg)
        } else {
            &[]
        };
        let z_tab = if a.n_rg > 0 {
            std::slice::from_raw_parts(a.z_tab, 2 * a.n_tr + 1)
        } else {
            &[]
        };
        let mu = std::slice::from_raw_parts(a.mu, a.out_p);
        let sd = std::slice::from_raw_parts(a.sd, a.out_p);
        let p = a.p;
        let out_p = a.out_p;
        let n_tr = a.n_tr;
        let n_rg = a.n_rg;
        let clip_q = a.clip_q;
        let use_zclip = a.use_zclip;
        let zclip = a.zclip;
        let rg_vals: &[f64] = if n_rg > 0 && !a.rg_vals.is_null() {
            std::slice::from_raw_parts(a.rg_vals, n_rg * n_tr)
        } else {
            &[]
        };

        run_par(|| {
            if active_threads() > 1 {
                oz.par_chunks_mut(out_p).enumerate().for_each(|(i, orow)| {
                    transform_row_into(
                        &xs[i * p..(i + 1) * p], orow, p, out_p, n_tr,
                        clip_q, use_zclip, zclip, n_rg, med, lo, hi, fl, rg_cols,
                        rg_vals, z_tab, mu, sd,
                    );
                });
            } else {
                for (i, orow) in oz.chunks_mut(out_p).enumerate() {
                    transform_row_into(
                        &xs[i * p..(i + 1) * p], orow, p, out_p, n_tr,
                        clip_q, use_zclip, zclip, n_rg, med, lo, hi, fl, rg_cols,
                        rg_vals, z_tab, mu, sd,
                    );
                }
            }
        });
        0
    }))
    .unwrap_or(-9)
}

// ---------------------------------------------------------------------------
// Cox partial likelihood (Breslow ties) with smooth L1 + L2 penalty — exact match to
// rankers._cox_nll_grad:
//   eta = clip(Z @ beta, -30, 30); w = exp(eta);
//   at_risk = max(cumsum(w)[end], 1e-300);
//   pull = reversed_cumsum(bincount(end, e_ord / at_risk, n));
//   loss = sum(e_ord * (log(at_risk) - eta)) / n + 0.5*l2*||b||^2 [+ l1*sum(sqrt(b^2+eps))]
//   grad = Z.T @ (w*pull - e_ord)/n + l2*b [+ l1*b/sqrt(b^2+eps)]
// Rows of zo are sorted by -t descending and end[i] = last index k with t[k] >= t[i].
// ---------------------------------------------------------------------------
#[repr(C)]
pub struct CoxArgs {
    pub n: usize,
    pub p: usize,
    pub zo: *const f64,     // n * p row-major
    pub zt: *const f64,     // p * n row-major (= zo^T contiguous)
    pub e_ord: *const f64,  // n
    pub end: *const u32,    // n
    pub l2: f64,
    pub l1: f64,
    pub eps: f64,
    pub beta: *const f64,   // p
    pub grad: *mut f64,     // p
}

#[no_mangle]
pub unsafe extern "C" fn nb_cox_loss_grad(args: *const CoxArgs) -> f64 {
    if args.is_null() {
        return f64::NAN;
    }
    let a = &*args;
    if a.n == 0 || a.p == 0 {
        return f64::NAN;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let n = a.n;
        let p = a.p;
        let zo = std::slice::from_raw_parts(a.zo, n * p);
        let zt = std::slice::from_raw_parts(a.zt, p * n);
        let eo = std::slice::from_raw_parts(a.e_ord, n);
        let end = std::slice::from_raw_parts(a.end, n);
        let beta = std::slice::from_raw_parts(a.beta, p);
        let grad = std::slice::from_raw_parts_mut(a.grad, p);
        let l2 = a.l2;
        let l1 = a.l1;
        let eps = a.eps;
        let nf = n as f64;

        let mut eta = vec![0.0f64; n];
        run_par(|| {
            if active_threads() > 1 {
                eta.par_iter_mut().enumerate().for_each(|(i, e)| {
                    *e = dot(&zo[i * p..(i + 1) * p], beta).clamp(-30.0, 30.0);
                });
            } else {
                for i in 0..n {
                    eta[i] = dot(&zo[i * p..(i + 1) * p], beta).clamp(-30.0, 30.0);
                }
            }
        });
        let mut w = vec![0.0f64; n];
        let mut cw = vec![0.0f64; n];
        let mut acc = 0.0f64;
        for i in 0..n {
            let wi = eta[i].exp();
            w[i] = wi;
            acc += wi;
            cw[i] = acc;
        }
        let mut at_risk = vec![0.0f64; n];
        let mut bin = vec![0.0f64; n];
        for j in 0..n {
            let ej = end[j] as usize;
            let ar = if ej < n { cw[ej] } else { cw[n - 1] }.max(1e-300);
            at_risk[j] = ar;
            bin[ej] += eo[j] / ar;
        }
        // pull[i] = sum_{k >= i} bin[k] (reversed cumsum).
        let mut pull = vec![0.0f64; n];
        let mut sacc = 0.0f64;
        for i in (0..n).rev() {
            sacc += bin[i];
            pull[i] = sacc;
        }
        let mut loss_lin = 0.0f64;
        let mut resid = vec![0.0f64; n];
        for i in 0..n {
            loss_lin += eo[i] * (at_risk[i].ln() - eta[i]);
            resid[i] = (w[i] * pull[i] - eo[i]) / nf;
        }
        let b_norm2 = dot(beta, beta);
        let mut loss = loss_lin / nf + 0.5 * l2 * b_norm2;
        if l1 > 0.0 {
            let mut s1 = 0.0;
            for j in 0..p {
                let sb = (beta[j] * beta[j] + eps).sqrt();
                s1 += sb;
            }
            loss += l1 * s1;
        }
        run_par(|| {
            if active_threads() > 1 {
                grad.par_iter_mut().enumerate().for_each(|(j, g)| {
                    let mut gj = dot(&zt[j * n..(j + 1) * n], &resid) + l2 * beta[j];
                    if l1 > 0.0 {
                        gj += l1 * beta[j] / (beta[j] * beta[j] + eps).sqrt();
                    }
                    *g = gj;
                });
            } else {
                for j in 0..p {
                    let mut gj = dot(&zt[j * n..(j + 1) * n], &resid) + l2 * beta[j];
                    if l1 > 0.0 {
                        gj += l1 * beta[j] / (beta[j] * beta[j] + eps).sqrt();
                    }
                    grad[j] = gj;
                }
            }
        });
        loss
    }))
    .unwrap_or(f64::NAN)
}

// ---------------------------------------------------------------------------
// Pairwise logistic kernels.
// Accumulate ds over pairs (chunked deterministically when running on >1 thread).
// ---------------------------------------------------------------------------
fn pair_ds(
    m_pairs: usize,
    ii: &[u32],
    jj: &[u32],
    s: &[f64],
    n: usize,
    use_weights: bool,
    wts: &[f64],
    threads_parallel: bool,
) -> (f64, Vec<f64>) {
    let m_denom = if use_weights { 1.0 } else { (m_pairs.max(1)) as f64 };
    let chunk = 16384usize;
    if threads_parallel && m_pairs > chunk {
        let parts: Vec<(f64, Vec<f64>)> = run_par(|| {
            (0..(m_pairs + chunk - 1) / chunk)
                .into_par_iter()
                .map(|c| {
                    let start = c * chunk;
                    let end = ((c + 1) * chunk).min(m_pairs);
                    let mut ds = vec![0.0f64; n];
                    let mut loss = 0.0f64;
                    for k in start..end {
                        let a = ii[k] as usize;
                        let b = jj[k] as usize;
                        let d = s[b] - s[a];
                        let wt = if use_weights { wts[k] } else { 1.0 };
                        loss += wt * softplus(d);
                        let g = wt * sigmoid(d) / m_denom;
                        ds[b] += g;
                        ds[a] -= g;
                    }
                    (loss, ds)
                })
                .collect()
        });
        let mut total_loss = 0.0;
        let mut out_ds = vec![0.0f64; n];
        for (l, v) in parts {
            total_loss += l;
            for i in 0..n {
                out_ds[i] += v[i];
            }
        }
        (total_loss, out_ds)
    } else {
        let mut loss = 0.0f64;
        let mut ds = vec![0.0f64; n];
        for k in 0..m_pairs {
            let a = ii[k] as usize;
            let b = jj[k] as usize;
            let d = s[b] - s[a];
            let wt = if use_weights { wts[k] } else { 1.0 };
            loss += wt * softplus(d);
            let g = wt * sigmoid(d) / m_denom;
            ds[b] += g;
            ds[a] -= g;
        }
        (loss, ds)
    }
}

// Linear pairwise logistic objective matching LinearPairM & SplinePairM:
//   s = clip(Z @ w, -30, 30); loss = mean(softplus(s[j]-s[i])) + 0.5*l2*(w@w)
//   grad = Z.T @ ds + l2*w  (where ds already divided by max(m_pairs, 1)).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nb_linear_pair_obj(
    n: usize,
    p: usize,
    m_pairs: usize,
    z: *const f64,      // n * p row-major
    zt: *const f64,     // p * n row-major
    ii: *const u32,
    jj: *const u32,
    l2: f64,
    w: *const f64,      // p
    grad: *mut f64,     // p
) -> f64 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0 || p == 0 {
            return 0.0;
        }
        let zs = std::slice::from_raw_parts(z, n * p);
        let zts = std::slice::from_raw_parts(zt, p * n);
        let iis = if m_pairs > 0 { std::slice::from_raw_parts(ii, m_pairs) } else { &[] };
        let jjs = if m_pairs > 0 { std::slice::from_raw_parts(jj, m_pairs) } else { &[] };
        let ws = std::slice::from_raw_parts(w, p);
        let gs = std::slice::from_raw_parts_mut(grad, p);

        let mut s = vec![0.0f64; n];
        if active_threads() > 1 {
            run_par(|| {
                s.par_iter_mut().enumerate().for_each(|(i, si)| {
                    *si = dot(&zs[i * p..(i + 1) * p], ws).clamp(-30.0, 30.0);
                });
            });
        } else {
            for i in 0..n {
                s[i] = dot(&zs[i * p..(i + 1) * p], ws).clamp(-30.0, 30.0);
            }
        }
        let (loss_pair, ds) = pair_ds(m_pairs, iis, jjs, &s, n, false, &[], active_threads() > 1);
        let b2 = dot(ws, ws);
        run_par(|| {
            if active_threads() > 1 {
                gs.par_iter_mut().enumerate().for_each(|(j, gj)| {
                    *gj = dot(&zts[j * n..(j + 1) * n], &ds) + l2 * ws[j];
                });
            } else {
                for j in 0..p {
                    gs[j] = dot(&zts[j * n..(j + 1) * n], &ds) + l2 * ws[j];
                }
            }
        });
        loss_pair / (m_pairs.max(1) as f64) + 0.5 * l2 * b2
    }))
    .unwrap_or(f64::NAN)
}

// Kernel (RKHS dual) pairwise logistic objective:
//   s0 = K @ a; s = clip(s0,-30,30) if do_clip != 0 else s0
//   loss = sum(wts[k]*softplus(s[j]-s[i]))  (or mean(...) when wts is null)
//          + 0.5*l2*(a @ s)
//   grad = K @ ds + l2*s
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nb_kernel_pair_obj(
    n: usize,
    m_pairs: usize,
    k_mat: *const f64,  // n * n row-major
    ii: *const u32,
    jj: *const u32,
    wts: *const f64,    // m_pairs or null for uniform mean
    do_clip: i32,
    l2: f64,
    a_vec: *const f64,  // n
    grad: *mut f64,     // n (output gradient; overwritten)
) -> f64 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0 {
            return 0.0;
        }
        let km = std::slice::from_raw_parts(k_mat, n * n);
        let iis = if m_pairs > 0 { std::slice::from_raw_parts(ii, m_pairs) } else { &[] };
        let jjs = if m_pairs > 0 { std::slice::from_raw_parts(jj, m_pairs) } else { &[] };
        let has_w = !wts.is_null();
        let wts_s: &[f64] = if has_w {
            std::slice::from_raw_parts(wts, m_pairs)
        } else {
            &[]
        };
        let av = std::slice::from_raw_parts(a_vec, n);
        let gs = std::slice::from_raw_parts_mut(grad, n);

        let mut s = vec![0.0f64; n];
        run_par(|| {
            if active_threads() > 1 {
                s.par_iter_mut().enumerate().for_each(|(i, si)| {
                    let v = dot(&km[i * n..(i + 1) * n], av);
                    *si = if do_clip != 0 { v.clamp(-30.0, 30.0) } else { v };
                });
            } else {
                for i in 0..n {
                    let v = dot(&km[i * n..(i + 1) * n], av);
                    s[i] = if do_clip != 0 { v.clamp(-30.0, 30.0) } else { v };
                }
            }
        });
        // Note penalty uses sum(wt*...) NOT divided by m when weights are supplied (PolyPairRG
        // normalizes w to sum to 1, so wt already incorporates averaging).
        let (loss_raw, ds) = pair_ds(m_pairs, iis, jjs, &s, n, has_w, wts_s, active_threads() > 1);
        let loss_pair = if has_w { loss_raw } else { loss_raw / (m_pairs.max(1) as f64) };
        let pen_term = 0.5 * l2 * dot(av, &s);
        let mut k_ds = vec![0.0f64; n];
        run_par(|| {
            if active_threads() > 1 {
                k_ds.par_iter_mut().enumerate().for_each(|(i, ki)| {
                    *ki = dot(&km[i * n..(i + 1) * n], &ds);
                });
            } else {
                for i in 0..n {
                    k_ds[i] = dot(&km[i * n..(i + 1) * n], &ds);
                }
            }
        });
        for i in 0..n {
            gs[i] = k_ds[i] + l2 * s[i];
        }
        loss_pair + pen_term
    }))
    .unwrap_or(f64::NAN)
}

// Pair objective on a precomputed score vector v (Codex `rankfit` / `perf_native.py` form):
//   d = v[j] - v[i]; loss = mean(softplus(d)); g = (bincount(j, sig(d)) - bincount(i, sig(d))) / m
#[no_mangle]
pub unsafe extern "C" fn nb_pair_obj_vec(
    n: usize,
    m_pairs: usize,
    v: *const f64,
    ii: *const u32,
    jj: *const u32,
    grad: *mut f64,
) -> f64 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0 {
            return 0.0;
        }
        let vs = std::slice::from_raw_parts(v, n);
        let iis = if m_pairs > 0 { std::slice::from_raw_parts(ii, m_pairs) } else { &[] };
        let jjs = if m_pairs > 0 { std::slice::from_raw_parts(jj, m_pairs) } else { &[] };
        let gs = std::slice::from_raw_parts_mut(grad, n);
        gs.fill(0.0);
        let mut loss = 0.0f64;
        let chunk = 16384usize;
        if active_threads() > 1 && m_pairs > chunk {
            let parts: Vec<(f64, Vec<f64>)> = run_par(|| {
                (0..(m_pairs + chunk - 1) / chunk)
                    .into_par_iter()
                    .map(|c| {
                        let start = c * chunk;
                        let end = ((c + 1) * chunk).min(m_pairs);
                        let mut g = vec![0.0f64; n];
                        let mut l = 0.0f64;
                        for k in start..end {
                            let d = vs[jjs[k] as usize] - vs[iis[k] as usize];
                            l += softplus(d);
                            let p = sigmoid(d);
                            g[jjs[k] as usize] += p;
                            g[iis[k] as usize] -= p;
                        }
                        (l, g)
                    })
                    .collect()
            });
            for (l, g) in parts {
                loss += l;
                for i in 0..n {
                    gs[i] += g[i];
                }
            }
        } else {
            for k in 0..m_pairs {
                let b = jjs[k] as usize;
                let a = iis[k] as usize;
                let d = vs[b] - vs[a];
                loss += softplus(d);
                let p = sigmoid(d);
                gs[b] += p;
                gs[a] -= p;
            }
        }
        let denom = (m_pairs.max(1)) as f64;
        for x in gs.iter_mut() {
            *x /= denom;
        }
        loss / denom
    }))
    .unwrap_or(f64::NAN)
}

// FISTA proximal loop for PairElasticNetM (exact match to Python loop):
//   step and thr = step*l1 precomputed identically to reference.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nb_pairenet_fit(
    n: usize,
    p: usize,
    m_pairs: usize,
    z: *const f64,      // n * p
    zt: *const f64,     // p * n
    ii: *const u32,
    jj: *const u32,
    l1: f64,
    l2: f64,
    max_iter: usize,
    step: f64,
    w_out: *mut f64,    // p (zeroed/overwritten)
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if n == 0 || p == 0 {
            return -1;
        }
        let zs = std::slice::from_raw_parts(z, n * p);
        let zts = std::slice::from_raw_parts(zt, p * n);
        let iis = if m_pairs > 0 { std::slice::from_raw_parts(ii, m_pairs) } else { &[] };
        let jjs = if m_pairs > 0 { std::slice::from_raw_parts(jj, m_pairs) } else { &[] };
        let wo = std::slice::from_raw_parts_mut(w_out, p);

        let mut w = vec![0.0f64; p];
        let mut y = vec![0.0f64; p];
        let mut tk = 1.0f64;
        let thr = step * l1;
        let m_denom = (m_pairs.max(1)) as f64;
        let par_on = active_threads() > 1;

        let mut s = vec![0.0f64; n];
        for _ in 0..max_iter {
            if par_on {
                run_par(|| {
                    s.par_iter_mut().enumerate().for_each(|(i, si)| {
                        *si = dot(&zs[i * p..(i + 1) * p], &y).clamp(-30.0, 30.0);
                    });
                });
            } else {
                for i in 0..n {
                    s[i] = dot(&zs[i * p..(i + 1) * p], &y).clamp(-30.0, 30.0);
                }
            }
            let mut ng = vec![0.0f64; n];
            for k in 0..m_pairs {
                let b = jjs[k] as usize;
                let a = iis[k] as usize;
                let g = sigmoid(s[b] - s[a]) / m_denom;
                ng[b] += g;
                ng[a] -= g;
            }
            let mut z_next = vec![0.0f64; p];
            if par_on {
                run_par(|| {
                    z_next.par_iter_mut().enumerate().for_each(|(j, zn)| {
                        let gw = dot(&zts[j * n..(j + 1) * n], &ng) + l2 * y[j];
                        *zn = y[j] - step * gw;
                    });
                });
            } else {
                for j in 0..p {
                    let gw = dot(&zts[j * n..(j + 1) * n], &ng) + l2 * y[j];
                    z_next[j] = y[j] - step * gw;
                }
            }
            let mut w_next = vec![0.0f64; p];
            for j in 0..p {
                let zn = z_next[j];
                w_next[j] = zn.signum() * (zn.abs() - thr).max(0.0);
            }
            let tk_next = 0.5 * (1.0 + (1.0 + 4.0 * tk * tk).sqrt());
            let mom = (tk - 1.0) / tk_next;
            for j in 0..p {
                y[j] = w_next[j] + mom * (w_next[j] - w[j]);
            }
            w = w_next;
            tk = tk_next;
        }
        wo.copy_from_slice(&w);
        0
    }))
    .unwrap_or(-9)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_ln_softplus_accurate() {
        for i in 0..2001 {
            let d = -80.0 + (i as f64) * 0.08;
            let ref_sp = (0.0f64).max(d) + (-d.abs()).exp().ln_1p();
            let sp = softplus(d);
            assert!((sp - ref_sp).abs() < 1e-13 * (1.0 + ref_sp.abs()), "d={} sp={} ref={}", d, sp, ref_sp);
            let ref_sig = if d >= 0.0 { 1.0 / (1.0 + (-d).exp()) } else { d.exp() / (1.0 + d.exp()) };
            assert!((sigmoid(d) - ref_sig).abs() < 1e-14, "d={} sig err", d);
        }
        for i in 0..1000 {
            let x = -(i as f64) * 0.7;
            let e1 = exp_nonpos(x);
            let e2 = x.exp();
            assert!((e1 - e2).abs() <= 2e-14 * e2, "x={} e1={} e2={}", x, e1, e2);
        }
    }

    fn brute_c(t: &[f64], e: &[f64], r: &[f64]) -> f64 {
        let n = t.len();
        let mut num = 0.0;
        let mut den = 0.0;
        for a in 0..n {
            if !(t[a].is_finite() && r[a].is_finite()) {
                continue;
            }
            for b in 0..n {
                if !(t[b].is_finite() && r[b].is_finite()) {
                    continue;
                }
                if e[a] != 0.0 && (t[a] < t[b] || (t[a] == t[b] && e[b] == 0.0)) {
                    den += 1.0;
                    if r[a] > r[b] {
                        num += 1.0;
                    } else if r[a] == r[b] {
                        num += 0.5;
                    }
                }
            }
        }
        if den > 0.0 { num / den } else { f64::NAN }
    }

    #[test]
    fn harrell_c_ties_censoring_matches_brute() {
        nb_set_threads(2);
        let n = 173usize;
        let models = 41usize;
        let mut t = vec![0.0; n];
        let mut e = vec![0.0; n];
        for i in 0..n {
            t[i] = ((i * 37) % 41) as f64; // lots of tied times
            e[i] = if (i * 13) % 5 < 2 { 0.0 } else { 1.0 };
        }
        t[5] = f64::NAN;
        let mut risks = vec![0.0; models * n];
        for m in 0..models {
            for i in 0..n {
                risks[m * n + i] = (((i * (m + 3)) % 19) as f64) * 0.5; // lots of risk ties
            }
            risks[m * n + 7] = f64::NAN;
        }
        let mut out = vec![0.0; models];
        let rc = unsafe {
            nb_harrell_c_batch(n, models, t.as_ptr(), e.as_ptr(), risks.as_ptr(), out.as_mut_ptr())
        };
        assert_eq!(rc, 0);
        for m in 0..models {
            let b = brute_c(&t, &e, &risks[m * n..(m + 1) * n]);
            assert!((out[m] - b).abs() < 1e-14, "m={} rust={} brute={}", m, out[m], b);
        }
        nb_set_threads(1);
    }

    #[test]
    fn build_pairs_exact_np_where_order() {
        nb_set_threads(2);
        let n = 80usize;
        let t: Vec<f64> = (0..n).map(|i| ((i * 11) % 23) as f64).collect();
        let e: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
        let cap = n * (n - 1) / 2;
        let mut oi = vec![u32::MAX; cap];
        let mut oj = vec![u32::MAX; cap];
        let cnt = unsafe { nb_build_pairs(n, t.as_ptr(), e.as_ptr(), oi.as_mut_ptr(), oj.as_mut_ptr()) };
        assert!(cnt >= 0 && (cnt as usize) <= cap);
        let mut ei = Vec::new();
        let mut ej = Vec::new();
        for i in 0..n {
            for j in 0..n {
                if e[i] == 1.0 && (t[i] < t[j] || (t[i] == t[j] && e[j] == 0.0)) {
                    ei.push(i as u32);
                    ej.push(j as u32);
                }
            }
        }
        assert_eq!(&oi[..cnt as usize], &ei[..]);
        assert_eq!(&oj[..cnt as usize], &ej[..]);
        nb_set_threads(1);
    }

    #[test]
    fn cox_grad_numeric() {
        nb_set_threads(1);
        let n = 37usize;
        let p = 9usize;
        let zo: Vec<f64> = (0..n * p).map(|k| ((k * 17 % 31) as f64 - 15.0) * 0.1).collect();
        let mut zt = vec![0.0; p * n];
        for i in 0..n {
            for j in 0..p {
                zt[j * n + i] = zo[i * p + j];
            }
        }
        let eo: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
        let end: Vec<u32> = (0..n).map(|i| (((i / 3) + 1) * 3 - 1).min(n - 1) as u32).collect();
        let mut grad = vec![0.0; p];
        let mut b = vec![0.0; p];
        for j in 0..p {
            b[j] = (j as f64 - 4.0) * 0.07;
        }
        let args = CoxArgs {
            n, p, zo: zo.as_ptr(), zt: zt.as_ptr(), e_ord: eo.as_ptr(), end: end.as_ptr(),
            l2: 0.3, l1: 0.07, eps: 1e-4, beta: b.as_ptr(), grad: grad.as_mut_ptr(),
        };
        unsafe { nb_cox_loss_grad(&args) };
        for j in 0..p {
            let h = 1e-6;
            let mut bp = b.clone();
            let mut bm = b.clone();
            bp[j] += h;
            bm[j] -= h;
            let mut dummy = vec![0.0; p];
            let mut ap = CoxArgs { beta: bp.as_ptr(), grad: dummy.as_mut_ptr(), ..args };
            let lp = unsafe { nb_cox_loss_grad(&ap) };
            ap = CoxArgs { beta: bm.as_ptr(), grad: dummy.as_mut_ptr(), ..args };
            let lm = unsafe { nb_cox_loss_grad(&ap) };
            let fd = (lp - lm) / (2.0 * h);
            assert!((fd - grad[j]).abs() < 1e-5, "j={} fd={} analytic={}", j, fd, grad[j]);
        }
    }

    #[test]
    fn pair_grad_numeric() {
        nb_set_threads(1);
        let n = 30usize;
        let p = 8usize;
        let z: Vec<f64> = (0..n * p).map(|k| ((k * 7 % 19) as f64 - 9.0) * 0.2).collect();
        let mut zt = vec![0.0; p * n];
        for i in 0..n {
            for j in 0..p {
                zt[j * n + i] = z[i * p + j];
            }
        }
        let t: Vec<f64> = (0..n).map(|i| (i * 3 % 25) as f64).collect();
        let e: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
        let cap = n * (n - 1) / 2;
        let mut ii = vec![0u32; cap];
        let mut jj = vec![0u32; cap];
        let m = unsafe { nb_build_pairs(n, t.as_ptr(), e.as_ptr(), ii.as_mut_ptr(), jj.as_mut_ptr()) } as usize;
        let l2 = 0.2;
        let mut w = vec![0.0; p];
        for j in 0..p {
            w[j] = (j as f64 - 3.0) * 0.05;
        }
        let mut grad = vec![0.0; p];
        let loss = unsafe { nb_linear_pair_obj(n, p, m, z.as_ptr(), zt.as_ptr(), ii.as_ptr(), jj.as_ptr(), l2, w.as_ptr(), grad.as_mut_ptr()) };
        assert!(loss.is_finite());
        for j in 0..p {
            let h = 1e-6;
            let mut wp = w.clone();
            let mut wm = w.clone();
            wp[j] += h;
            wm[j] -= h;
            let mut dg = vec![0.0; p];
            let lp = unsafe { nb_linear_pair_obj(n, p, m, z.as_ptr(), zt.as_ptr(), ii.as_ptr(), jj.as_ptr(), l2, wp.as_ptr(), dg.as_mut_ptr()) };
            let lm = unsafe { nb_linear_pair_obj(n, p, m, z.as_ptr(), zt.as_ptr(), ii.as_ptr(), jj.as_ptr(), l2, wm.as_ptr(), dg.as_mut_ptr()) };
            assert!(((lp - lm) / (2.0 * h) - grad[j]).abs() < 1e-6);
        }
        // Kernel matrix K symmetric positive-definite-ish (Z @ Z.T + I)
        let mut kmat = vec![0.0f64; n * n];
        for a in 0..n {
            for b in 0..n {
                kmat[a * n + b] = dot(&z[a * p..(a + 1) * p], &z[b * p..(b + 1) * p]) / (p as f64) + if a == b { 1.0 } else { 0.0 };
            }
        }
        let mut a0 = vec![0.0; n];
        for i in 0..n { a0[i] = (i as f64 - 10.0) * 0.01; }
        let mut gk = vec![0.0; n];
        let do_clip = 0;
        unsafe { nb_kernel_pair_obj(n, m, kmat.as_ptr(), ii.as_ptr(), jj.as_ptr(), std::ptr::null(), do_clip, 0.05, a0.as_ptr(), gk.as_mut_ptr()) };
        for j in 0..p {
            let h = 1e-6;
            let mut ap = a0.clone();
            let mut am = a0.clone();
            ap[j] += h; am[j] -= h;
            let mut dg = vec![0.0; n];
            let lp = unsafe { nb_kernel_pair_obj(n, m, kmat.as_ptr(), ii.as_ptr(), jj.as_ptr(), std::ptr::null(), do_clip, 0.05, ap.as_ptr(), dg.as_mut_ptr()) };
            let lm = unsafe { nb_kernel_pair_obj(n, m, kmat.as_ptr(), ii.as_ptr(), jj.as_ptr(), std::ptr::null(), do_clip, 0.05, am.as_ptr(), dg.as_mut_ptr()) };
            assert!(((lp - lm) / (2.0 * h) - gk[j]).abs() < 1e-6);
        }
    }

    #[test]
    fn prep_rg_table_transform_consistent() {
        nb_set_threads(2);
        let n = 60usize;
        let p = 4usize;
        let mut x = vec![0.0; n * p];
        for i in 0..n {
            x[i * p + 0] = ((i * 7) % 53) as f64;
            x[i * p + 1] = 5.0; // constant -> not RG
            x[i * p + 2] = if i % 4 == 0 { f64::NAN } else { i as f64 }; // NaN share > 0.05 -> flag
            x[i * p + 3] = ((i * 3) % 5) as f64; // 5 unique -> <=10 so not RG
        }
        // z_tab computed in Rust test approximating normal quantile only for self-consistency check:
        // Use simple rational approximation just for round-trip lookup check (not exactness test):
        let mut ztab = vec![0.0; 2 * n + 1];
        for (k, z) in ztab.iter_mut().enumerate() {
            *z = (k as f64) * 0.001;
        }
        let max_op = 2 * p;
        let mut med = vec![0.0; p];
        let mut lo = vec![0.0; p];
        let mut hi = vec![0.0; p];
        let mut fl = vec![0u32; p];
        let mut rg_cols = vec![0u32; max_op];
        let mut rg_vals = vec![0.0; max_op * n];
        let mut mu = vec![0.0; max_op];
        let mut sd = vec![0.0; max_op];
        let mut info = vec![0i64; 3];
        let fa = PrepFitArgs {
            n, p, max_op, rank_gauss: 1, flags: 1, clip_q: 1,
            x: x.as_ptr(), z_tab: ztab.as_ptr(),
            med: med.as_mut_ptr(), lo: lo.as_mut_ptr(), hi: hi.as_mut_ptr(),
            fl: fl.as_mut_ptr(), rg_cols: rg_cols.as_mut_ptr(), rg_vals: rg_vals.as_mut_ptr(),
            mu: mu.as_mut_ptr(), sd: sd.as_mut_ptr(), info: info.as_mut_ptr(),
        };
        assert_eq!(unsafe { nb_prep_fit(&fa) }, 0);
        let out_p = info[0] as usize;
        let n_fl = info[1] as usize;
        let n_rg = info[2] as usize;
        assert_eq!(out_p, p + 1);
        assert_eq!(n_fl, 1);
        assert_eq!(fl[0], 2u32);
        assert_eq!(n_rg, 2); // col 0 and median-imputed col 2 both have >10 unique values
        assert_eq!(rg_cols[0], 0u32);
        assert_eq!(rg_cols[1], 2u32);
        let mut out_z = vec![0.0; n * out_p];
        let ta = PrepTrArgs {
            n, p, out_p, n_tr: n, clip_q: 1, use_zclip: 0, zclip: 0.0,
            n_rg, x: x.as_ptr(), med: med.as_ptr(), lo: lo.as_ptr(), hi: hi.as_ptr(),
            fl: fl.as_ptr(), rg_cols: rg_cols.as_ptr(), rg_vals: rg_vals.as_ptr(),
            z_tab: ztab.as_ptr(), mu: mu.as_ptr(), sd: sd.as_ptr(), out_z: out_z.as_mut_ptr(),
        };
        assert_eq!(unsafe { nb_prep_transform(&ta) }, 0);
        assert!(out_z.iter().all(|v| v.is_finite()));
        // Identical input rows must yield identical transformed rows (exact equality):
        let mut xd = vec![0.0f64; n * p];
        for i in 0..n {
            let src = i % 6;
            for j in 0..p {
                xd[i * p + j] = x[src * p + j];
            }
        }
        let mut out_zd = vec![0.0f64; n * out_p];
        let ta_d = PrepTrArgs { x: xd.as_ptr(), out_z: out_zd.as_mut_ptr(), ..ta };
        assert_eq!(unsafe { nb_prep_transform(&ta_d) }, 0);
        for i in 0..n {
            for k in 0..n {
                if i % 6 == k % 6 {
                    for j in 0..out_p {
                        assert_eq!(out_zd[i * out_p + j], out_zd[k * out_p + j]);
                    }
                }
            }
        }
        // Thread-count invariance (2 threads vs 1 thread -> same numerical result):
        nb_set_threads(1);
        let mut out_z1 = vec![0.0f64; n * out_p];
        let ta1 = PrepTrArgs { out_z: out_z1.as_mut_ptr(), ..ta };
        assert_eq!(unsafe { nb_prep_transform(&ta1) }, 0);
        for (a, b) in out_z.iter().zip(out_z1.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        nb_set_threads(1);
    }
}
