//! Exact numbers computed only when needed: every number carries float bounds on its exact value, and decisions (signs,
//! comparisons) are made from those bounds; only when they cannot decide is the exact value computed, from the
//! operations that made the number (and kept, so it is computed once). The exact values are those of the plain
//! exact computation (`Exact` fractions), so every decision is the same; the bounds only save the work, which on
//! curves with many crossings is large (their exact coordinates grow with every split, see `Curves::split`).

use super::curves::Exact;
use num_traits::Signed;
use std::cmp::Ordering;
use std::sync::{Arc, Mutex, PoisonError};

/// An exact number, kept as float bounds and the operation that made it (see the module).
#[derive(Clone)]
pub(crate) struct Lazy(Arc<Node>);

struct Node {
    lo: f64,
    hi: f64,
    state: Mutex<State>,
}

enum State {
    Done(Exact),
    // A float, exactly.
    Float(f64),
    Add(Lazy, Lazy),
    Sub(Lazy, Lazy),
    Mul(Lazy, Lazy),
    Div(Lazy, Lazy),
    // `a + (b - a) t`.
    Lerp(Lazy, Lazy, Lazy),
    // Twice the signed area of the triangle of three points (see `curves::orient_exact`).
    Orient([Lazy; 6]),
    // `r / (r - l)`: where a segment from a point at level `r` to one at level `l` crosses level 0.
    Ratio(Lazy, Lazy),
}

impl std::fmt::Debug for Lazy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Lazy[{}, {}]", self.0.lo, self.0.hi)
    }
}

// Bounds widened by one float each way (a float operation is off by at most half of that), unbounded where unknown.
fn down(x: f64) -> f64 {
    if x.is_nan() {
        f64::NEG_INFINITY
    } else if x.is_infinite() {
        x
    } else {
        x.next_down()
    }
}

fn up(x: f64) -> f64 {
    if x.is_nan() {
        f64::INFINITY
    } else if x.is_infinite() {
        x
    } else {
        x.next_up()
    }
}

type Bounds = (f64, f64);

fn add((a, b): Bounds, (c, d): Bounds) -> Bounds {
    (down(a + c), up(b + d))
}

fn sub((a, b): Bounds, (c, d): Bounds) -> Bounds {
    (down(a - d), up(b - c))
}

fn mul((a, b): Bounds, (c, d): Bounds) -> Bounds {
    let products = [a * c, a * d, b * c, b * d];
    if products.iter().any(|x| x.is_nan()) {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    (down(products.into_iter().fold(f64::INFINITY, f64::min)), up(products.into_iter().fold(f64::NEG_INFINITY, f64::max)))
}

fn div(x: Bounds, (c, d): Bounds) -> Bounds {
    if c <= 0. && d >= 0. {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    let (a, b) = x;
    let quotients = [a / c, a / d, b / c, b / d];
    if quotients.iter().any(|x| x.is_nan()) {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }
    (down(quotients.into_iter().fold(f64::INFINITY, f64::min)), up(quotients.into_iter().fold(f64::NEG_INFINITY, f64::max)))
}

impl Lazy {
    fn new((lo, hi): Bounds, state: State) -> Self {
        Self(Arc::new(Node { lo, hi, state: Mutex::new(state) }))
    }

    /// A float, exactly.
    #[must_use]
    pub fn float(x: f64) -> Self {
        assert!(x.is_finite(), "a finite number");
        Self::new((x, x), State::Float(x))
    }

    /// An exact number.
    #[must_use]
    pub fn exact(x: Exact) -> Self {
        let v = x.to_f64().value();
        Self::new((down(v), up(v)), State::Done(x))
    }

    fn bounds(&self) -> Bounds {
        (self.0.lo, self.0.hi)
    }

    /// `a + (b - a) t`.
    #[must_use]
    pub fn lerp(a: &Self, b: &Self, t: &Self) -> Self {
        let bounds = add(a.bounds(), mul(sub(b.bounds(), a.bounds()), t.bounds()));
        Self::new(bounds, State::Lerp(a.clone(), b.clone(), t.clone()))
    }

    /// Twice the signed area of the triangle `a`, `b`, `c` (positive counter-clockwise).
    #[must_use]
    pub fn orient(a: &[Self; 2], b: &[Self; 2], c: &[Self; 2]) -> Self {
        let (ax, ay, bx, by, cx, cy) = (a[0].bounds(), a[1].bounds(), b[0].bounds(), b[1].bounds(), c[0].bounds(), c[1].bounds());
        let bounds = sub(mul(sub(bx, ax), sub(cy, ay)), mul(sub(by, ay), sub(cx, ax)));
        Self::new(bounds, State::Orient([a[0].clone(), a[1].clone(), b[0].clone(), b[1].clone(), c[0].clone(), c[1].clone()]))
    }

    /// `r / (r - l)`.
    #[must_use]
    pub fn ratio(r: &Self, l: &Self) -> Self {
        let bounds = div(r.bounds(), sub(r.bounds(), l.bounds()));
        Self::new(bounds, State::Ratio(r.clone(), l.clone()))
    }

    // The operands, if the exact value is not known yet.
    fn operands(&self) -> Vec<Self> {
        match &*self.0.state.lock().unwrap_or_else(PoisonError::into_inner) {
            State::Done(_) | State::Float(_) => vec![],
            State::Add(a, b) | State::Sub(a, b) | State::Mul(a, b) | State::Div(a, b) | State::Ratio(a, b) => vec![a.clone(), b.clone()],
            State::Lerp(a, b, t) => vec![a.clone(), b.clone(), t.clone()],
            State::Orient(p) => p.to_vec(),
        }
    }

    // The exact value of a number whose operands' exact values are known (or of a float); stored.
    fn settle(&self) -> Exact {
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        let value = match &*state {
            State::Done(x) => return x.clone(),
            State::Float(x) => Exact::try_from(*x).expect("a finite number"),
            State::Add(a, b) => a.known() + b.known(),
            State::Sub(a, b) => a.known() - b.known(),
            State::Mul(a, b) => a.known() * b.known(),
            State::Div(a, b) => a.known() / b.known(),
            State::Lerp(a, b, t) => {
                let a = a.known();
                &a + (b.known() - &a) * t.known()
            }
            State::Orient(p) => {
                let [ax, ay, bx, by, cx, cy] = p.each_ref().map(Self::known);
                (&bx - &ax) * (&cy - &ay) - (&by - &ay) * (&cx - &ax)
            }
            State::Ratio(r, l) => {
                let r = r.known();
                &r / (&r - l.known())
            }
        };
        // (The operands are let go: only the value is needed from now on.)
        *state = State::Done(value.clone());
        value
    }

    // The exact value, known already.
    fn known(&self) -> Exact {
        match &*self.0.state.lock().unwrap_or_else(PoisonError::into_inner) {
            State::Done(x) => x.clone(),
            _ => unreachable!("operands are settled first"),
        }
    }

    /// The exact value (computed now, operands first, without recursion: the operations can be nested deeply).
    #[must_use]
    pub fn value(&self) -> Exact {
        let mut stack = vec![(self.clone(), false)];
        while let Some((x, ready)) = stack.pop() {
            if ready {
                x.settle();
                continue;
            }
            let operands = x.operands();
            stack.push((x, true));
            stack.extend(operands.into_iter().map(|o| (o, false)));
        }
        self.known()
    }

    /// The sign: from the bounds where they decide, else exactly.
    #[must_use]
    pub fn signum(&self) -> Ordering {
        if self.0.lo > 0. {
            Ordering::Greater
        } else if self.0.hi < 0. {
            Ordering::Less
        } else {
            let x = self.value();
            if x.is_zero() {
                Ordering::Equal
            } else if x.is_positive() {
                Ordering::Greater
            } else {
                Ordering::Less
            }
        }
    }

    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.signum() == Ordering::Equal
    }

    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.signum() == Ordering::Less
    }

    #[must_use]
    pub fn is_positive(&self) -> bool {
        self.signum() == Ordering::Greater
    }

    /// The order of two numbers: from the bounds where they decide, else exactly.
    #[must_use]
    pub fn compare(&self, other: &Self) -> Ordering {
        if self.0.hi < other.0.lo {
            Ordering::Less
        } else if self.0.lo > other.0.hi {
            Ordering::Greater
        } else if Arc::ptr_eq(&self.0, &other.0) {
            Ordering::Equal
        } else {
            self.value().cmp(&other.value())
        }
    }

    /// A float near the value (within its bounds; exactly rounded only where the bounds are one float).
    #[must_use]
    pub fn approximate(&self) -> f64 {
        let (lo, hi) = self.bounds();
        if lo.is_finite() && hi.is_finite() {
            lo + (hi - lo) / 2.
        } else {
            self.value().to_f64().value()
        }
    }

    /// The float bounds on the value.
    #[must_use]
    pub fn interval(&self) -> (f64, f64) {
        self.bounds()
    }
}

impl std::ops::Add for &Lazy {
    type Output = Lazy;
    fn add(self, other: &Lazy) -> Lazy {
        Lazy::new(add(self.bounds(), other.bounds()), State::Add(self.clone(), other.clone()))
    }
}

impl std::ops::Sub for &Lazy {
    type Output = Lazy;
    fn sub(self, other: &Lazy) -> Lazy {
        Lazy::new(sub(self.bounds(), other.bounds()), State::Sub(self.clone(), other.clone()))
    }
}

impl std::ops::Mul for &Lazy {
    type Output = Lazy;
    fn mul(self, other: &Lazy) -> Lazy {
        Lazy::new(mul(self.bounds(), other.bounds()), State::Mul(self.clone(), other.clone()))
    }
}

impl std::ops::Div for &Lazy {
    type Output = Lazy;
    fn div(self, other: &Lazy) -> Lazy {
        Lazy::new(div(self.bounds(), other.bounds()), State::Div(self.clone(), other.clone()))
    }
}
