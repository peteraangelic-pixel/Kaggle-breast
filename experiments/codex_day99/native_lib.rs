//! Numeric kernels for the Day 99 survival ranking task.
//! FFI contracts require valid contiguous buffers, as checked by the Python wrapper.
use rayon::prelude::*;

struct Bit(Vec<u64>);
impl Bit {
    fn new(n: usize) -> Self { Self(vec![0; n + 1]) }
    fn add(&mut self, pos: usize) {
        let mut i = pos + 1;
        while i < self.0.len() {
            self.0[i] += 1;
            i += i & i.wrapping_neg();
        }
    }
    fn sum(&self, mut i: usize) -> u64 {
        let mut s = 0;
        while i != 0 { s += self.0[i]; i &= i - 1; }
        s
    }
}
fn metric(order: &[usize], time: &[f64], event: &[f64], risk: &[f64]) -> f64 {
    let n = risk.len();
    let mut by_risk: Vec<usize> = (0..n).collect();
    by_risk.sort_unstable_by(|&a,&b| risk[a].partial_cmp(&risk[b]).unwrap());
    let mut rank = vec![0; n];
    for (k, &i) in by_risk.iter().enumerate() {
        rank[i] = if k > 0 && risk[i] == risk[by_risk[k-1]] {
            rank[by_risk[k-1]]
        } else { k };
    }
    let mut tree = Bit::new(n);
    let (mut seen, mut pairs, mut points) = (0_u64, 0_u64, 0_u64);
    let mut pos = 0;
    while pos < n {
        let mut end = pos+1;
        while end < n && time[order[end]] == time[order[pos]] { end += 1; }
        let group = &order[pos..end];
        for &i in group {
            if event[i] == 0. { tree.add(rank[i]); seen += 1; }
        }
        for &i in group {
            if event[i] != 0. {
                let below = tree.sum(rank[i]);
                let equal = tree.sum(rank[i]+1) - below;
                points += 2*below + equal;
                pairs += seen;
            }
        }
        for &i in group {
            if event[i] != 0. { tree.add(rank[i]); seen += 1; }
        }
        pos = end;
    }
    if pairs == 0 { f64::NAN } else { points as f64 / (2.*pairs as f64) }
}
#[no_mangle]
pub unsafe extern "C" fn day99_metric(n: usize, models: usize, t: *const f64,
    e: *const f64, r: *const f64, result: *mut f64) {
    let (t,e,r,out) = (std::slice::from_raw_parts(t,n), std::slice::from_raw_parts(e,n),
        std::slice::from_raw_parts(r,n*models), std::slice::from_raw_parts_mut(result,models));
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a,&b| t[b].partial_cmp(&t[a]).unwrap());
    out.par_iter_mut().zip(r.par_chunks_exact(n))
        .for_each(|(o,row)| *o = metric(&order, t,e,row));
}
// Stable logistic loss and sigmoid, in one pass. Each parallel chunk owns its
// gradient buffer. Reduction occurs in deterministic chunk order.
fn chunk(v: &[f64], i: &[u32], j: &[u32]) -> (f64, Vec<f64>) {
    let mut g = vec![0.; v.len()];
    let mut loss = 0.;
    for (&a,&b) in i.iter().zip(j) {
        let (a,b) = (a as usize,b as usize);
        let d = v[b] - v[a];
        let q = (-d.abs()).exp();
        let p = if d >= 0. { 1./(1.+q) } else { q/(1.+q) };
        loss += d.max(0.) + q.ln_1p();
        g[b] += p;
        g[a] -= p;
    }
    (loss,g)
}
#[no_mangle]
pub unsafe extern "C" fn day99_pair(n: usize, pairs: usize, values: *const f64,
    i: *const u32, j: *const u32, gradient: *mut f64) -> f64 {
    let (v,i,j,out) = (std::slice::from_raw_parts(values,n), std::slice::from_raw_parts(i,pairs),
        std::slice::from_raw_parts(j,pairs), std::slice::from_raw_parts_mut(gradient,n));
    let partials: Vec<_> = i.par_chunks(16384).zip(j.par_chunks(16384))
        .map(|(a,b)| chunk(v,a,b)).collect();
    out.fill(0.);
    let mut loss = 0.;
    for (l,g) in partials {
        loss += l;
        for (x,y) in out.iter_mut().zip(g) { *x += y; }
    }
    for x in out { *x /= pairs as f64; }
    loss / pairs as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn exact_ties() {
        let t = [2.,2.,2.,1.,3.]; let e = [1.,0.,1.,1.,0.];
        let r = [4.,2.,4.,4.,1.]; let order = [4,0,1,2,3];
        let mut p = 0.; let mut n = 0.;
        for a in 0..t.len() { for b in 0..t.len() {
            if e[a]==1. && (t[a]<t[b] || (t[a]==t[b] && e[b]==0.)) {
                n+=1.; p+=if r[a]>r[b] {1.} else if r[a]==r[b] {0.5} else {0.};
            }
        }}
        assert_eq!(metric(&order,&t,&e,&r),p/n);
    }
    #[test] fn large_logits() {
        let (loss,g) = chunk(&[-1000.,1000.], &[0,1], &[1,0]);
        assert_eq!(loss,2000.);
        assert_eq!(g,vec![-1.,1.]);
    }
}
