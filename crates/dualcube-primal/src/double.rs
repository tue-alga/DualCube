//! Double-double numbers (about 32 significant digits: a float and the float of its rounding error,
//! [Dekker 1971](https://doi.org/10.1007/BF01397083)), and the sparse linear systems of the polycube map solved in them
//! (see `intrinsic_map`).

use std::ops::{Add, Div, Mul, Neg, Sub};

/// A number `hi + lo`, with `|lo|` at most half a unit in the last place of `hi`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Double {
    hi: f64,
    lo: f64,
}

// `a + b` exactly, as the rounded sum and its error (Knuth).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let z = s - a;
    (s, (a - (s - z)) + (b - z))
}

// `a + b` exactly, for `|a| >= |b|`.
fn quick_two_sum(a: f64, b: f64) -> Double {
    let s = a + b;
    Double { hi: s, lo: b - (s - a) }
}

impl Double {
    pub(crate) const ZERO: Self = Self { hi: 0., lo: 0. };

    /// The nearest float.
    pub(crate) fn to_f64(self) -> f64 {
        self.hi + self.lo
    }
}

impl From<f64> for Double {
    fn from(x: f64) -> Self {
        Self { hi: x, lo: 0. }
    }
}

impl Add for Double {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        let (s, e) = two_sum(self.hi, other.hi);
        let (t, f) = two_sum(self.lo, other.lo);
        let e = e + t;
        let r = quick_two_sum(s, e);
        quick_two_sum(r.hi, r.lo + f)
    }
}

impl Neg for Double {
    type Output = Self;
    fn neg(self) -> Self {
        Self { hi: -self.hi, lo: -self.lo }
    }
}

impl Sub for Double {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        self + -other
    }
}

impl Mul for Double {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        // (The product of the high parts exactly, by a fused multiply-add.)
        let p = self.hi * other.hi;
        let e = self.hi.mul_add(other.hi, -p);
        quick_two_sum(p, e + (self.hi * other.lo + self.lo * other.hi))
    }
}

impl Div for Double {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        // (Long division in two steps.)
        let q1 = self.hi / other.hi;
        let r = self - other * Self::from(q1);
        let q2 = r.hi / other.hi;
        let r = r - other * Self::from(q2);
        let q3 = r.hi / other.hi;
        quick_two_sum(q1, q2) + Self::from(q3)
    }
}

/// Solve `A x = b` for a sparse matrix given by its rows (`rows[i]` holds the entries `(j, a_ij)`) and two right-hand
/// sides, by Gaussian elimination without pivoting, each time the unknown with the fewest unknowns left in its row
/// (minimum degree, which keeps the rows short; on the system of a surface patch the work grows little faster than
/// its size, where a band grows with its square). Stable in any order for a diagonally dominant matrix (its pivots stay
/// positive and its entries do not grow).
pub(crate) fn solve_sparse(rows: &[Vec<(usize, Double)>], rhs: &mut [[Double; 2]]) -> Vec<[f64; 2]> {
    use std::cmp::Reverse;
    use std::collections::{BTreeMap, BinaryHeap};
    let n = rows.len();
    // Per row its entries off the diagonal among the unknowns left, and its diagonal. The pattern is kept symmetric
    // (an entry at `(i, j)` has one at `(j, i)`, zero if need be), so a row's entries are also its column's.
    let mut off: Vec<BTreeMap<usize, Double>> = vec![BTreeMap::new(); n];
    let mut diagonal = vec![Double::ZERO; n];
    for (i, row) in rows.iter().enumerate() {
        for &(j, value) in row {
            if i == j {
                diagonal[i] = diagonal[i] + value;
            } else {
                let entry = off[i].entry(j).or_insert(Double::ZERO);
                *entry = *entry + value;
                off[j].entry(i).or_insert(Double::ZERO);
            }
        }
    }
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = (0..n).map(|i| Reverse((off[i].len(), i))).collect();
    let mut eliminated = vec![false; n];
    // In the order of elimination: the unknown and its row at that time.
    let mut upper: Vec<(usize, Vec<(usize, Double)>)> = Vec::with_capacity(n);
    while let Some(Reverse((degree, k))) = heap.pop() {
        if eliminated[k] || degree != off[k].len() {
            continue;
        }
        eliminated[k] = true;
        let row: Vec<(usize, Double)> = std::mem::take(&mut off[k]).into_iter().collect();
        let (pivot, pivot_rhs) = (diagonal[k], rhs[k]);
        for &(i, _) in &row {
            let factor = off[i].remove(&k).unwrap_or(Double::ZERO) / pivot;
            for &(j, value) in &row {
                if j == i {
                    diagonal[i] = diagonal[i] - factor * value;
                } else {
                    let entry = off[i].entry(j).or_insert(Double::ZERO);
                    *entry = *entry - factor * value;
                }
            }
            for c in 0..2 {
                rhs[i][c] = rhs[i][c] - factor * pivot_rhs[c];
            }
        }
        for &(i, _) in &row {
            heap.push(Reverse((off[i].len(), i)));
        }
        upper.push((k, row));
    }
    let mut x = vec![[Double::ZERO; 2]; n];
    for (k, row) in upper.iter().rev() {
        let mut sum = rhs[*k];
        for &(j, value) in row {
            for c in 0..2 {
                sum[c] = sum[c] - value * x[j][c];
            }
        }
        x[*k] = sum.map(|s| s / diagonal[*k]);
    }
    x.into_iter().map(|p| p.map(Double::to_f64)).collect()
}
