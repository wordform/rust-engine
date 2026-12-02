//! MODULE: math
//! PURPOSE: Basic 2D geometry types (Vec2, Rect), tolerances and NaN-safe float helpers.
//! PUBLIC API:
//!   consts EPS_DIST, EPS_ANGLE, EPS_AREA, EPS_REL, COORD_LIMIT
//!   fn min_f64(a,b)->f64, max_f64(a,b)->f64        NaN-ignoring, deterministic for +-0
//!   fn clamp(x,lo,hi)->f64                          never panics
//!   fn approx_eq(a,b,abs_tol)->bool, approx_zero(a,tol)->bool
//!   fn lerp(a,b,t)->f64, safe_div(n,d)->Option<f64>, hypot(x,y)->f64
//!   struct Vec2 {x,y} (points); new, ZERO, dot, cross, length, length_sq, distance,
//!       distance_sq, try_normalize(min_len), normalized, perp, lerp, midpoint,
//!       min, max, abs, is_finite, is_sane, approx_eq; operators + - * / neg += -= *=
//!   struct Rect {min,max} (points, axis-aligned); EMPTY, new, from_corners, from_points,
//!       is_empty, width, height, area, center, include_point, include_rect, union,
//!       intersection, intersects, contains_point, contains_rect, inflate, translate
//! DEPENDS ON: none (core only)
//! STATUS / KNOWN LIMITS: Task 1 done. `Vec2::cross` is a plain f64 formula, NOT a robust
//!   predicate (Task 2). No rotation / angles yet (need own sin/cos/atan2, Task 3).
//!   Rect with infinite sides is allowed but width/height/area may be NaN or inf.
//! CHANGELOG:
//!   Task 1: created Vec2, Rect, tolerances, float helpers, tests.

use core::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// Default distance tolerance in points (1e-9 pt).
pub const EPS_DIST: f64 = 1e-9;
/// Default angle tolerance in radians.
pub const EPS_ANGLE: f64 = 1e-12;
/// Default area tolerance in square points.
pub const EPS_AREA: f64 = 1e-12;
/// Relative tolerance used by `approx_eq` (scaled by the larger magnitude).
pub const EPS_REL: f64 = 1e-12;
/// Largest |coordinate| (points) the engine promises to treat accurately.
/// Larger finite values must not crash or hang, but accuracy is not guaranteed.
pub const COORD_LIMIT: f64 = 1e9;

/// Minimum of two values. If exactly one is NaN the other is returned.
/// If the values compare equal (including +0 and -0) `a` is returned, so the
/// result is deterministic on every platform.
#[inline]
pub fn min_f64(a: f64, b: f64) -> f64 {
    if b < a || a.is_nan() {
        b
    } else {
        a
    }
}

/// Maximum of two values. Same NaN and signed-zero rules as `min_f64`.
#[inline]
pub fn max_f64(a: f64, b: f64) -> f64 {
    if b > a || a.is_nan() {
        b
    } else {
        a
    }
}

/// Clamp `x` into `[lo, hi]`. Never panics: if `lo > hi` it returns `lo`;
/// a NaN `x` is returned unchanged.
#[inline]
pub fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// True if `a` and `b` are equal within `abs_tol` (same units as the values)
/// or within `EPS_REL` of the larger magnitude. NaN and mismatched infinities
/// are never equal; identical infinities are.
pub fn approx_eq(a: f64, b: f64, abs_tol: f64) -> bool {
    if a == b {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let scale = max_f64(a.abs(), b.abs());
    let tol = max_f64(abs_tol, EPS_REL * scale);
    (a - b).abs() <= tol
}

/// True if `|a| <= tol`. NaN gives false.
#[inline]
pub fn approx_zero(a: f64, tol: f64) -> bool {
    a.abs() <= tol
}

/// Linear interpolation `a + (b - a) * t`, written so that `t = 0` returns
/// exactly `a` and `t = 1` returns exactly `b` for finite inputs.
/// `t` is not clamped.
#[inline]
pub fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a * (1.0 - t) + b * t
}

/// `n / d`, or `None` if `d == 0` or the quotient is not finite.
#[inline]
pub fn safe_div(n: f64, d: f64) -> Option<f64> {
    if d == 0.0 {
        return None;
    }
    let q = n / d;
    if q.is_finite() {
        Some(q)
    } else {
        None
    }
}

/// `sqrt(x*x + y*y)` without overflow or underflow of the intermediate squares.
/// Returns NaN if any input is NaN, +inf if any input is infinite (and none NaN).
/// Uses only IEEE `+ * /` and `sqrt`, so it is bit-identical on native and WASM.
pub fn hypot(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    let ay = y.abs();
    if ax.is_infinite() || ay.is_infinite() {
        return f64::INFINITY;
    }
    let m = max_f64(ax, ay);
    if m == 0.0 {
        return 0.0;
    }
    if m < 1e150 && m > 1e-150 {
        (ax * ax + ay * ay).sqrt()
    } else {
        let sx = ax / m;
        let sy = ay / m;
        m * (sx * sx + sy * sy).sqrt()
    }
}

/// 2D point or vector. Units: points. Axes: x right, y up for the math in this
/// engine (positive rotation is counter-clockwise when y points up).
/// `==` is exact; use `approx_eq` for tolerance comparisons.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    /// The origin / zero vector.
    pub const ZERO: Vec2 = Vec2 { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f64, y: f64) -> Vec2 {
        Vec2 { x, y }
    }

    /// Dot product (points squared).
    #[inline]
    pub fn dot(self, o: Vec2) -> f64 {
        self.x * o.x + self.y * o.y
    }

    /// 2D cross product `self.x*o.y - self.y*o.x` (points squared).
    /// Positive when `o` is counter-clockwise from `self`. NOT robust near zero;
    /// use the orientation predicate (Task 2) for decisions.
    #[inline]
    pub fn cross(self, o: Vec2) -> f64 {
        self.x * o.y - self.y * o.x
    }

    /// Squared length (points squared). May overflow to inf for huge values.
    #[inline]
    pub fn length_sq(self) -> f64 {
        self.x * self.x + self.y * self.y
    }

    /// Length in points, overflow-safe (see `hypot`).
    #[inline]
    pub fn length(self) -> f64 {
        hypot(self.x, self.y)
    }

    /// Distance to `o` in points.
    #[inline]
    pub fn distance(self, o: Vec2) -> f64 {
        (self - o).length()
    }

    /// Squared distance to `o` (points squared).
    #[inline]
    pub fn distance_sq(self, o: Vec2) -> f64 {
        (self - o).length_sq()
    }

    /// Unit vector in the same direction, or `None` if the length is not finite,
    /// is zero, or is `<= min_len` (points). Never returns NaN components.
    pub fn try_normalize(self, min_len: f64) -> Option<Vec2> {
        let len = self.length();
        if !len.is_finite() || len <= 0.0 || len <= min_len {
            return None;
        }
        let r = Vec2::new(self.x / len, self.y / len);
        if r.is_finite() {
            Some(r)
        } else {
            None
        }
    }

    /// Unit vector, or `None` for a zero-length or non-finite vector.
    #[inline]
    pub fn normalized(self) -> Option<Vec2> {
        self.try_normalize(0.0)
    }

    /// Rotated 90 degrees counter-clockwise (y up): `(-y, x)`.
    #[inline]
    pub fn perp(self) -> Vec2 {
        Vec2::new(-self.y, self.x)
    }

    /// Interpolate toward `o`; `t = 0` gives `self`, `t = 1` gives `o` exactly.
    #[inline]
    pub fn lerp(self, o: Vec2, t: f64) -> Vec2 {
        Vec2::new(lerp(self.x, o.x, t), lerp(self.y, o.y, t))
    }

    /// Midpoint, computed as `a*0.5 + b*0.5` so it cannot overflow.
    #[inline]
    pub fn midpoint(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x * 0.5 + o.x * 0.5, self.y * 0.5 + o.y * 0.5)
    }

    /// Component-wise minimum (NaN-ignoring, see `min_f64`).
    #[inline]
    pub fn min(self, o: Vec2) -> Vec2 {
        Vec2::new(min_f64(self.x, o.x), min_f64(self.y, o.y))
    }

    /// Component-wise maximum (NaN-ignoring, see `max_f64`).
    #[inline]
    pub fn max(self, o: Vec2) -> Vec2 {
        Vec2::new(max_f64(self.x, o.x), max_f64(self.y, o.y))
    }

    /// Component-wise absolute value.
    #[inline]
    pub fn abs(self) -> Vec2 {
        Vec2::new(self.x.abs(), self.y.abs())
    }

    /// True if both components are finite (not NaN, not infinite).
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    /// True if finite and both |components| are `<= COORD_LIMIT`.
    #[inline]
    pub fn is_sane(self) -> bool {
        self.is_finite() && self.x.abs() <= COORD_LIMIT && self.y.abs() <= COORD_LIMIT
    }

    /// Component-wise `approx_eq` with an absolute tolerance in points.
    #[inline]
    pub fn approx_eq(self, o: Vec2, abs_tol: f64) -> bool {
        approx_eq(self.x, o.x, abs_tol) && approx_eq(self.y, o.y, abs_tol)
    }
}

impl Add for Vec2 {
    type Output = Vec2;
    #[inline]
    fn add(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x + o.x, self.y + o.y)
    }
}
impl Sub for Vec2 {
    type Output = Vec2;
    #[inline]
    fn sub(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x - o.x, self.y - o.y)
    }
}
impl Neg for Vec2 {
    type Output = Vec2;
    #[inline]
    fn neg(self) -> Vec2 {
        Vec2::new(-self.x, -self.y)
    }
}
impl Mul<f64> for Vec2 {
    type Output = Vec2;
    #[inline]
    fn mul(self, s: f64) -> Vec2 {
        Vec2::new(self.x * s, self.y * s)
    }
}
impl Mul<Vec2> for f64 {
    type Output = Vec2;
    #[inline]
    fn mul(self, v: Vec2) -> Vec2 {
        Vec2::new(self * v.x, self * v.y)
    }
}
/// Division by zero gives inf/NaN components (no panic); use `safe_div` or
/// `try_normalize` when the divisor comes from external data.
impl Div<f64> for Vec2 {
    type Output = Vec2;
    #[inline]
    fn div(self, s: f64) -> Vec2 {
        Vec2::new(self.x / s, self.y / s)
    }
}
impl AddAssign for Vec2 {
    #[inline]
    fn add_assign(&mut self, o: Vec2) {
        self.x += o.x;
        self.y += o.y;
    }
}
impl SubAssign for Vec2 {
    #[inline]
    fn sub_assign(&mut self, o: Vec2) {
        self.x -= o.x;
        self.y -= o.y;
    }
}
impl MulAssign<f64> for Vec2 {
    #[inline]
    fn mul_assign(&mut self, s: f64) {
        self.x *= s;
        self.y *= s;
    }
}

/// Axis-aligned rectangle, units: points. Edges are inclusive.
/// A rect is empty when `min > max` on either axis or any coordinate is NaN;
/// `Rect::EMPTY` is the canonical empty rect and the identity for `union`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub min: Vec2,
    pub max: Vec2,
}

impl Rect {
    /// Canonical empty rect (min = +inf, max = -inf).
    pub const EMPTY: Rect = Rect {
        min: Vec2 { x: f64::INFINITY, y: f64::INFINITY },
        max: Vec2 { x: f64::NEG_INFINITY, y: f64::NEG_INFINITY },
    };

    /// Rect from two corner coordinates in any order. NaN input gives `EMPTY`.
    #[inline]
    pub fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Rect {
        Rect::from_corners(Vec2::new(x0, y0), Vec2::new(x1, y1))
    }

    /// Rect spanning two opposite corners in any order. NaN input gives `EMPTY`.
    pub fn from_corners(a: Vec2, b: Vec2) -> Rect {
        if a.x.is_nan() || a.y.is_nan() || b.x.is_nan() || b.y.is_nan() {
            return Rect::EMPTY;
        }
        Rect { min: a.min(b), max: a.max(b) }
    }

    /// Bounding box of points. Non-finite points are ignored; no points gives `EMPTY`.
    pub fn from_points(points: &[Vec2]) -> Rect {
        let mut r = Rect::EMPTY;
        for p in points {
            r.include_point(*p);
        }
        r
    }

    /// True if the rect contains no points (`min > max` or NaN).
    #[inline]
    pub fn is_empty(&self) -> bool {
        !(self.min.x <= self.max.x && self.min.y <= self.max.y)
    }

    /// Width in points; 0 for an empty rect.
    #[inline]
    pub fn width(&self) -> f64 {
        if self.is_empty() {
            0.0
        } else {
            self.max.x - self.min.x
        }
    }

    /// Height in points; 0 for an empty rect.
    #[inline]
    pub fn height(&self) -> f64 {
        if self.is_empty() {
            0.0
        } else {
            self.max.y - self.min.y
        }
    }

    /// Area in square points; 0 for an empty rect.
    #[inline]
    pub fn area(&self) -> f64 {
        self.width() * self.height()
    }

    /// Center point, or `None` for an empty rect.
    pub fn center(&self) -> Option<Vec2> {
        if self.is_empty() {
            None
        } else {
            Some(self.min.midpoint(self.max))
        }
    }

    /// Grow to include `p`. Non-finite points are ignored. An empty rect
    /// becomes the single point `p`.
    pub fn include_point(&mut self, p: Vec2) {
        if !p.is_finite() {
            return;
        }
        if self.is_empty() {
            self.min = p;
            self.max = p;
            return;
        }
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    /// Grow to include all of `other` (no-op if `other` is empty).
    pub fn include_rect(&mut self, other: &Rect) {
        *self = self.union(other);
    }

    /// Smallest rect containing both. `EMPTY` is the identity.
    pub fn union(&self, other: &Rect) -> Rect {
        if self.is_empty() {
            return if other.is_empty() { Rect::EMPTY } else { *other };
        }
        if other.is_empty() {
            return *self;
        }
        Rect { min: self.min.min(other.min), max: self.max.max(other.max) }
    }

    /// Overlap of both rects, or `EMPTY` if disjoint. Touching edges or corners
    /// give a zero-width or zero-height (still non-empty) rect.
    pub fn intersection(&self, other: &Rect) -> Rect {
        if self.is_empty() || other.is_empty() {
            return Rect::EMPTY;
        }
        let lo = self.min.max(other.min);
        let hi = self.max.min(other.max);
        if lo.x > hi.x || lo.y > hi.y {
            Rect::EMPTY
        } else {
            Rect { min: lo, max: hi }
        }
    }

    /// True if the rects share at least one point (touching counts).
    #[inline]
    pub fn intersects(&self, other: &Rect) -> bool {
        !self.intersection(other).is_empty()
    }

    /// True if `p` lies inside or on the border. NaN points and empty rects give false.
    #[inline]
    pub fn contains_point(&self, p: Vec2) -> bool {
        p.x >= self.min.x && p.x <= self.max.x && p.y >= self.min.y && p.y <= self.max.y
    }

    /// True if `other` lies fully inside `self`. An empty `other` is contained
    /// in everything; a non-empty `other` is never contained in an empty rect.
    pub fn contains_rect(&self, other: &Rect) -> bool {
        if other.is_empty() {
            return true;
        }
        if self.is_empty() {
            return false;
        }
        other.min.x >= self.min.x
            && other.min.y >= self.min.y
            && other.max.x <= self.max.x
            && other.max.y <= self.max.y
    }

    /// Grow every side by `d` points (negative shrinks). Gives `EMPTY` if the
    /// rect is empty, `d` is NaN, or shrinking inverts the rect.
    pub fn inflate(&self, d: f64) -> Rect {
        if self.is_empty() {
            return Rect::EMPTY;
        }
        let r = Rect {
            min: Vec2::new(self.min.x - d, self.min.y - d),
            max: Vec2::new(self.max.x + d, self.max.y + d),
        };
        if r.is_empty() {
            Rect::EMPTY
        } else {
            r
        }
    }

    /// Move by `v` points. Empty (or NaN result) gives `EMPTY`.
    pub fn translate(&self, v: Vec2) -> Rect {
        if self.is_empty() {
            return Rect::EMPTY;
        }
        let r = Rect { min: self.min + v, max: self.max + v };
        if r.is_empty() {
            Rect::EMPTY
        } else {
            r
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiny seeded generator so property tests are deterministic.
    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn next_f64(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64()
        }
        fn rect(&mut self) -> Rect {
            Rect::new(
                self.range(-100.0, 100.0),
                self.range(-100.0, 100.0),
                self.range(-100.0, 100.0),
                self.range(-100.0, 100.0),
            )
        }
    }

    #[test]
    fn min_max_nan_and_zero() {
        assert_eq!(min_f64(1.0, 2.0), 1.0);
        assert_eq!(max_f64(1.0, 2.0), 2.0);
        assert_eq!(min_f64(f64::NAN, 2.0), 2.0);
        assert_eq!(min_f64(2.0, f64::NAN), 2.0);
        assert_eq!(max_f64(f64::NAN, 2.0), 2.0);
        assert_eq!(max_f64(2.0, f64::NAN), 2.0);
        assert!(min_f64(f64::NAN, f64::NAN).is_nan());
        // equal values (including +-0) return the first argument
        assert!(min_f64(-0.0, 0.0).is_sign_negative());
        assert!(min_f64(0.0, -0.0).is_sign_positive());
        assert!(max_f64(-0.0, 0.0).is_sign_negative());
    }

    #[test]
    fn clamp_never_panics() {
        assert_eq!(clamp(5.0, 0.0, 1.0), 1.0);
        assert_eq!(clamp(-5.0, 0.0, 1.0), 0.0);
        assert_eq!(clamp(0.5, 0.0, 1.0), 0.5);
        assert_eq!(clamp(0.5, 2.0, 1.0), 2.0); // lo > hi
        assert!(clamp(f64::NAN, 0.0, 1.0).is_nan());
        assert_eq!(clamp(0.5, f64::NAN, f64::NAN), 0.5);
    }

    #[test]
    fn approx_eq_cases() {
        assert!(approx_eq(1.0, 1.0 + 1e-10, EPS_DIST));
        assert!(!approx_eq(1.0, 1.1, EPS_DIST));
        assert!(approx_eq(1e12, 1e12 + 0.5, 0.0)); // relative tolerance
        assert!(approx_eq(f64::INFINITY, f64::INFINITY, 1.0));
        assert!(!approx_eq(f64::INFINITY, 1e308, 1.0));
        assert!(!approx_eq(f64::NAN, f64::NAN, 1.0));
        assert!(!approx_eq(f64::INFINITY, f64::NEG_INFINITY, 1.0));
        assert!(approx_zero(1e-10, EPS_DIST));
        assert!(!approx_zero(f64::NAN, EPS_DIST));
    }

    #[test]
    fn lerp_endpoints_exact() {
        assert_eq!(lerp(0.1, 0.7, 0.0), 0.1);
        assert_eq!(lerp(0.1, 0.7, 1.0), 0.7);
        assert_eq!(lerp(0.0, 10.0, 0.5), 5.0);
        let a = Vec2::new(1.0, 2.0);
        let b = Vec2::new(3.0, -6.0);
        assert_eq!(a.lerp(b, 0.0), a);
        assert_eq!(a.lerp(b, 1.0), b);
        assert_eq!(a.lerp(b, 0.5), Vec2::new(2.0, -2.0));
    }

    #[test]
    fn safe_div_cases() {
        assert_eq!(safe_div(1.0, 2.0), Some(0.5));
        assert_eq!(safe_div(1.0, 0.0), None);
        assert_eq!(safe_div(1.0, -0.0), None);
        assert_eq!(safe_div(1e308, 1e-308), None); // overflow
        assert_eq!(safe_div(f64::NAN, 1.0), None);
    }

    #[test]
    fn hypot_cases() {
        assert_eq!(hypot(3.0, 4.0), 5.0);
        assert_eq!(hypot(-3.0, -4.0), 5.0);
        assert_eq!(hypot(0.0, 0.0), 0.0);
        let big = hypot(1e200, 1e200);
        assert!(big.is_finite());
        assert!((big / 1e200 - 2f64.sqrt()).abs() < 1e-12);
        let tiny = hypot(1e-200, 1e-200);
        assert!(tiny > 0.0);
        assert!((tiny / 1e-200 - 2f64.sqrt()).abs() < 1e-12);
        assert_eq!(hypot(1e-160, 0.0), 1e-160);
        assert!(hypot(f64::NAN, 1.0).is_nan());
        assert!(hypot(1.0, f64::NAN).is_nan());
        assert_eq!(hypot(f64::INFINITY, 1.0), f64::INFINITY);
        assert!(hypot(f64::NAN, f64::INFINITY).is_nan());
    }

    #[test]
    fn vec2_basic_ops() {
        let a = Vec2::new(1.0, 2.0);
        let b = Vec2::new(3.0, -4.0);
        assert_eq!(a + b, Vec2::new(4.0, -2.0));
        assert_eq!(a - b, Vec2::new(-2.0, 6.0));
        assert_eq!(-a, Vec2::new(-1.0, -2.0));
        assert_eq!(a * 2.0, Vec2::new(2.0, 4.0));
        assert_eq!(2.0 * a, Vec2::new(2.0, 4.0));
        assert_eq!(b / 2.0, Vec2::new(1.5, -2.0));
        let mut c = a;
        c += b;
        assert_eq!(c, Vec2::new(4.0, -2.0));
        c -= b;
        assert_eq!(c, a);
        c *= 3.0;
        assert_eq!(c, Vec2::new(3.0, 6.0));
        assert_eq!(Vec2::default(), Vec2::ZERO);
        // division by zero must not panic
        let d = a / 0.0;
        assert!(!d.is_finite());
    }

    #[test]
    fn vec2_dot_cross_perp() {
        let x = Vec2::new(1.0, 0.0);
        let y = Vec2::new(0.0, 1.0);
        assert_eq!(x.dot(y), 0.0);
        assert_eq!(x.cross(y), 1.0);
        assert_eq!(y.cross(x), -1.0);
        assert_eq!(x.perp(), y);
        assert_eq!(y.perp(), Vec2::new(-1.0, 0.0));
        assert_eq!(x.cross(x), 0.0);
    }

    #[test]
    fn vec2_length_distance() {
        let a = Vec2::new(3.0, 4.0);
        assert_eq!(a.length(), 5.0);
        assert_eq!(a.length_sq(), 25.0);
        assert_eq!(Vec2::ZERO.distance(a), 5.0);
        assert_eq!(Vec2::ZERO.distance_sq(a), 25.0);
        assert!(Vec2::new(1e300, 1e300).length().is_finite());
        assert!(Vec2::new(1e300, 1e300).length_sq().is_infinite());
        assert!(Vec2::new(f64::NAN, 0.0).length().is_nan());
    }

    #[test]
    fn vec2_normalize() {
        assert_eq!(Vec2::new(3.0, 4.0).normalized(), Some(Vec2::new(0.6, 0.8)));
        assert_eq!(Vec2::ZERO.normalized(), None);
        assert_eq!(Vec2::new(f64::NAN, 1.0).normalized(), None);
        assert_eq!(Vec2::new(f64::INFINITY, 1.0).normalized(), None);
        assert_eq!(Vec2::new(1e-10, 0.0).try_normalize(EPS_DIST), None);
        let small = Vec2::new(1e-8, 0.0).try_normalize(EPS_DIST);
        assert!(small.is_some());
        assert!(small.unwrap_or(Vec2::ZERO).approx_eq(Vec2::new(1.0, 0.0), 1e-12));
        let huge = Vec2::new(1e200, 1e200).normalized();
        assert!(huge.is_some());
        let h = huge.unwrap_or(Vec2::ZERO);
        assert!((h.length() - 1.0).abs() < 1e-12);
        let sub = Vec2::new(1e-320, 0.0).normalized();
        assert_eq!(sub, Some(Vec2::new(1.0, 0.0)));
    }

    #[test]
    fn vec2_min_max_abs_midpoint() {
        let a = Vec2::new(1.0, 5.0);
        let b = Vec2::new(3.0, 2.0);
        assert_eq!(a.min(b), Vec2::new(1.0, 2.0));
        assert_eq!(a.max(b), Vec2::new(3.0, 5.0));
        assert_eq!(Vec2::new(-1.0, 2.0).abs(), Vec2::new(1.0, 2.0));
        assert_eq!(a.midpoint(b), Vec2::new(2.0, 3.5));
        // no overflow
        let m = Vec2::new(1.7e308, 0.0).midpoint(Vec2::new(1.7e308, 0.0));
        assert!(m.is_finite());
    }

    #[test]
    fn vec2_finite_sane_approx() {
        assert!(Vec2::new(1.0, 2.0).is_finite());
        assert!(!Vec2::new(f64::NAN, 2.0).is_finite());
        assert!(!Vec2::new(1.0, f64::INFINITY).is_finite());
        assert!(Vec2::new(COORD_LIMIT, -COORD_LIMIT).is_sane());
        assert!(!Vec2::new(COORD_LIMIT * 2.0, 0.0).is_sane());
        assert!(!Vec2::new(f64::NAN, 0.0).is_sane());
        assert!(Vec2::new(1.0, 1.0).approx_eq(Vec2::new(1.0 + 1e-10, 1.0), EPS_DIST));
        assert!(!Vec2::new(1.0, 1.0).approx_eq(Vec2::new(1.1, 1.0), EPS_DIST));
    }

    #[test]
    fn vec2_random_properties() {
        let mut g = Lcg(12345);
        for _ in 0..500 {
            let a = Vec2::new(g.range(-1e6, 1e6), g.range(-1e6, 1e6));
            let b = Vec2::new(g.range(-1e6, 1e6), g.range(-1e6, 1e6));
            assert_eq!(a.cross(b), -b.cross(a));
            assert_eq!(a.dot(b), b.dot(a));
            assert_eq!(a.distance(b), b.distance(a));
            let naive = a.length_sq().sqrt();
            assert!((a.length() - naive).abs() <= 1e-9 * naive.max(1.0));
            if let Some(n) = a.normalized() {
                assert!((n.length() - 1.0).abs() < 1e-12);
                assert!(n.cross(a).abs() <= 1e-6 * a.length().max(1.0));
            }
            assert_eq!(a.lerp(b, 0.0), a);
            assert_eq!(a.lerp(b, 1.0), b);
        }
    }

    #[test]
    fn rect_construction() {
        let r = Rect::new(5.0, 6.0, 1.0, 2.0);
        assert_eq!(r.min, Vec2::new(1.0, 2.0));
        assert_eq!(r.max, Vec2::new(5.0, 6.0));
        assert!(!r.is_empty());
        assert_eq!(r.width(), 4.0);
        assert_eq!(r.height(), 4.0);
        assert_eq!(r.area(), 16.0);
        assert_eq!(r.center(), Some(Vec2::new(3.0, 4.0)));
        assert!(Rect::new(f64::NAN, 0.0, 1.0, 1.0).is_empty());
        assert!(Rect::EMPTY.is_empty());
        assert_eq!(Rect::EMPTY.area(), 0.0);
        assert_eq!(Rect::EMPTY.width(), 0.0);
        assert_eq!(Rect::EMPTY.center(), None);
        // a single point is a valid, non-empty, zero-area rect
        let p = Rect::new(2.0, 2.0, 2.0, 2.0);
        assert!(!p.is_empty());
        assert_eq!(p.area(), 0.0);
    }

    #[test]
    fn rect_from_points_and_include() {
        assert!(Rect::from_points(&[]).is_empty());
        let pts = [
            Vec2::new(1.0, 1.0),
            Vec2::new(f64::NAN, 5.0),
            Vec2::new(-2.0, 3.0),
            Vec2::new(f64::INFINITY, 0.0),
            Vec2::new(4.0, -1.0),
        ];
        let r = Rect::from_points(&pts);
        assert_eq!(r, Rect::new(-2.0, -1.0, 4.0, 3.0));
        // all non-finite gives empty
        assert!(Rect::from_points(&[Vec2::new(f64::NAN, f64::NAN)]).is_empty());
        let mut e = Rect::EMPTY;
        e.include_point(Vec2::new(3.0, 4.0));
        assert_eq!(e, Rect::new(3.0, 4.0, 3.0, 4.0));
        e.include_point(Vec2::new(f64::NAN, 0.0));
        assert_eq!(e, Rect::new(3.0, 4.0, 3.0, 4.0));
        e.include_rect(&Rect::new(0.0, 0.0, 1.0, 1.0));
        assert_eq!(e, Rect::new(0.0, 0.0, 3.0, 4.0));
        e.include_rect(&Rect::EMPTY);
        assert_eq!(e, Rect::new(0.0, 0.0, 3.0, 4.0));
    }

    #[test]
    fn rect_union_intersection() {
        let a = Rect::new(0.0, 0.0, 2.0, 2.0);
        let b = Rect::new(1.0, 1.0, 3.0, 3.0);
        assert_eq!(a.union(&b), Rect::new(0.0, 0.0, 3.0, 3.0));
        assert_eq!(a.intersection(&b), Rect::new(1.0, 1.0, 2.0, 2.0));
        assert_eq!(a.union(&Rect::EMPTY), a);
        assert_eq!(Rect::EMPTY.union(&a), a);
        assert!(Rect::EMPTY.union(&Rect::EMPTY).is_empty());
        assert!(a.intersection(&Rect::EMPTY).is_empty());
        let far = Rect::new(10.0, 10.0, 11.0, 11.0);
        assert!(a.intersection(&far).is_empty());
        assert!(!a.intersects(&far));
        // touching edge: non-empty, zero width
        let touch = Rect::new(2.0, 0.0, 4.0, 2.0);
        let t = a.intersection(&touch);
        assert!(!t.is_empty());
        assert_eq!(t.width(), 0.0);
        assert!(a.intersects(&touch));
        // touching corner
        assert!(a.intersects(&Rect::new(2.0, 2.0, 3.0, 3.0)));
    }

    #[test]
    fn rect_contains() {
        let a = Rect::new(0.0, 0.0, 10.0, 10.0);
        assert!(a.contains_point(Vec2::new(5.0, 5.0)));
        assert!(a.contains_point(Vec2::new(0.0, 10.0))); // border inclusive
        assert!(!a.contains_point(Vec2::new(10.1, 5.0)));
        assert!(!a.contains_point(Vec2::new(f64::NAN, 5.0)));
        assert!(!Rect::EMPTY.contains_point(Vec2::new(0.0, 0.0)));
        assert!(!Rect::EMPTY.contains_point(Vec2::new(f64::INFINITY, f64::INFINITY)));
        assert!(a.contains_rect(&Rect::new(1.0, 1.0, 9.0, 9.0)));
        assert!(a.contains_rect(&a));
        assert!(!a.contains_rect(&Rect::new(-1.0, 1.0, 9.0, 9.0)));
        assert!(a.contains_rect(&Rect::EMPTY));
        assert!(!Rect::EMPTY.contains_rect(&a));
        assert!(Rect::EMPTY.contains_rect(&Rect::EMPTY));
    }

    #[test]
    fn rect_inflate_translate() {
        let a = Rect::new(0.0, 0.0, 4.0, 2.0);
        assert_eq!(a.inflate(1.0), Rect::new(-1.0, -1.0, 5.0, 3.0));
        assert_eq!(a.inflate(-1.0), Rect::new(1.0, 1.0, 3.0, 1.0)); // zero height, still non-empty
        assert!(a.inflate(-1.5).is_empty()); // inverts in y
        assert!(a.inflate(f64::NAN).is_empty());
        assert!(Rect::EMPTY.inflate(5.0).is_empty());
        assert_eq!(a.translate(Vec2::new(1.0, -1.0)), Rect::new(1.0, -1.0, 5.0, 1.0));
        assert!(Rect::EMPTY.translate(Vec2::new(1.0, 1.0)).is_empty());
        assert!(a.translate(Vec2::new(f64::NAN, 0.0)).is_empty());
    }

    #[test]
    fn rect_huge_values_do_not_crash() {
        let r = Rect::new(-1e300, -1e300, 1e300, 1e300);
        assert!(!r.is_empty());
        let _ = r.area(); // may be inf, must not panic
        let _ = r.center();
        let _ = r.inflate(1e300);
        let _ = r.union(&Rect::new(0.0, 0.0, 1.0, 1.0));
        let inf = Rect::new(f64::NEG_INFINITY, 0.0, f64::INFINITY, 1.0);
        assert!(inf.contains_point(Vec2::new(1e300, 0.5)));
        assert!(!inf.contains_point(Vec2::new(f64::NAN, 0.5)));
    }

    #[test]
    fn rect_random_properties() {
        let mut g = Lcg(987654321);
        for _ in 0..500 {
            let a = g.rect();
            let b = g.rect();
            let u = a.union(&b);
            let i = a.intersection(&b);
            assert!(u.contains_rect(&a));
            assert!(u.contains_rect(&b));
            assert!(a.contains_rect(&i));
            assert!(b.contains_rect(&i));
            assert_eq!(i, b.intersection(&a));
            assert_eq!(u, b.union(&a));
            assert_eq!(a.intersects(&b), !i.is_empty());
            // inclusion-exclusion: |A| + |B| - |A and B| <= |bbox(A or B)|
            assert!(a.area() + b.area() - i.area() <= u.area() + 1e-9);
        }
    }
}
