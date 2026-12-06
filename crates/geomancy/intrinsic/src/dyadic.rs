//! Exact sums and products of floats: every float is an integer times a power of two, and so are their sums and
//! products, without the reductions (greatest common divisors) of general fractions.

use dashu_base::{Abs, BitTest};
use dashu_int::IBig;
use std::cmp::Ordering;

/// An exact number `m * 2^e`.
#[derive(Clone, Debug)]
pub struct Dyadic {
    m: IBig,
    e: i64,
}

impl Dyadic {
    /// A finite float, exactly.
    #[must_use]
    pub fn new(x: f64) -> Self {
        assert!(x.is_finite(), "a finite number");
        let bits = x.to_bits();
        let sign = if bits >> 63 == 1 { -1 } else { 1 };
        let exponent = ((bits >> 52) & 0x7ff) as i64;
        let fraction = (bits & ((1 << 52) - 1)) as i64;
        // (Subnormal numbers have no implicit leading bit.)
        let (mantissa, e) = if exponent == 0 { (fraction, -1074) } else { (fraction | (1 << 52), exponent - 1075) };
        Self { m: IBig::from(sign * mantissa), e }
    }

    // Both with the smaller exponent.
    fn aligned(&self, other: &Self) -> (IBig, IBig, i64) {
        let e = self.e.min(other.e);
        (&self.m << (self.e - e) as usize, &other.m << (other.e - e) as usize, e)
    }

    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        let (a, b, e) = self.aligned(other);
        Self { m: a + b, e }
    }

    #[must_use]
    pub fn sub(&self, other: &Self) -> Self {
        let (a, b, e) = self.aligned(other);
        Self { m: a - b, e }
    }

    #[must_use]
    pub fn mul(&self, other: &Self) -> Self {
        Self { m: &self.m * &other.m, e: self.e + other.e }
    }

    #[must_use]
    pub fn abs(&self) -> Self {
        Self { m: self.m.clone().abs(), e: self.e }
    }

    /// A float within one unit in its last place.
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        // (Cut to 64 significant bits first, which keeps the integer within range, then rounded to a float.)
        let bits = self.m.bit_len() as i64;
        let shift = (bits - 64).max(0);
        let m = (&self.m >> shift as usize).to_f64().value();
        m * 2f64.powi((self.e + shift) as i32)
    }
}

impl PartialEq for Dyadic {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Dyadic {}

impl PartialOrd for Dyadic {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Dyadic {
    fn cmp(&self, other: &Self) -> Ordering {
        let (a, b, _) = self.aligned(other);
        a.cmp(&b)
    }
}
