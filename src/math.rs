//! MODULE: math
//! PURPOSE: Basic 2D geometry types (Vec2, Rect, Affine), tolerances, NaN-safe float helpers and a robust orientation predicate.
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
//!   fn orient2d(a,b,c)->f64   exact-sign orientation (>0 CCW, <0 CW, 0 collinear; NaN if non-finite)
//!   fn orientation(a,b,c)->Option<Orientation>;  enum Orientation {Clockwise, Collinear,
//!       CounterClockwise} with sign(), reversed()
//!   fn diff_of_products(a,b,c,d)->f64   a*b - c*d with exactly computed products
//!   struct Affine {a,b,c,d,e,f} ([a b c d e f] = PDF/SVG layout; e,f in points); IDENTITY, new,
//!       translation, scale, scale_about, shear, rotation_cos_sin, rotation_about_cos_sin,
//!       rotation(angle), rotation_about(angle, center),
//!       apply, apply_vector, then, determinant, determinant_sign, is_orientation_reversing,
//!       inverse, is_invertible, is_finite, is_identity, translation_part, approx_eq,
//!       to_array, from_array, from_slice, transform_rect; operators Affine*Affine, Affine*Vec2
//!   consts PI, FRAC_PI_2, TAU, TRIG_MAX_ARG (1e8 rad), MAX_POLY_DEGREE (8)
//!   fn sin(x), cos(x), sin_cos(x)->(sin,cos)   radians; own deterministic code (no libm); NaN if non-finite or |x|>TRIG_MAX_ARG
//!   fn atan(x), atan2(y,x)                     radians in [-pi/2,pi/2] / [-pi,pi]; C99 special cases
//!   fn exp(x), ln(x), pow(x,y)                 deterministic; C99 special cases; see accuracy notes on each
//!   struct Roots (fixed capacity, ascending, no duplicates): EMPTY, as_slice, len, is_empty
//!   fn solve_quadratic(a,b,c), solve_cubic(a,b,c,d), solve_quartic(a,b,c,d,e) -> Roots   real roots, a x^n + ...
//!   fn solve_poly(coeffs)->Option<Roots>, solve_poly_in(coeffs, lo, hi)->Option<Roots>   ascending-power coefficients, degree <= 8
//! DEPENDS ON: none (core only)
//! STATUS / KNOWN LIMITS: Tasks 1-3 done. `Vec2::cross` is a plain f64 formula, NOT a robust
//!   predicate: use `orient2d`/`orientation` for decisions. `orient2d` sign is exact for finite
//!   input whose non-zero coordinates are >= ~2^-400 of the largest |coordinate| (rescales by
//!   powers of two against overflow); the magnitude it returns is approximate. No decomposition
//!   of an Affine into rotation/scale/skew yet (atan2 now exists). `Affine::inverse` gives `None`
//!   when the determinant under/overflows (e.g. uniform scale beyond about 1e+-150).
//!   Rect with infinite sides is allowed but width/height/area may be NaN or inf.
//!   Task 3: sin/cos/atan/exp/ln are accurate to ~1-2 ulp, pow to ~1e-15 (integer |y|<=16) or
//!   ~1e-16*(1+|y ln x|) otherwise, and are bit-identical on every device (only + - * / sqrt floor
//!   and bit ops). sin/cos return NaN for |x| > 1e8 rad (no Payne-Hanek reduction). `pow` is fuzzy
//!   by a few ulps of `y ln|x|` at the overflow edge (e.g. pow(2,1024) may be finite). Root solvers:
//!   degree <= 8, real roots only, doubles (extrema within rounding noise of zero) reported once,
//!   roots within ~1e-8 relative of a multiple root may merge, roots that overflow f64 are dropped.
//!   Closed form only for degree <= 2; higher degrees use derivative bracketing + bit bisection.
//!   File is over 3000 lines (about 3300): the owner decides on splitting.
//! CHANGELOG:
//!   Task 3: added deterministic sin/cos/sin_cos/atan/atan2/exp/ln/pow, Roots, solve_quadratic/
//!     cubic/quartic, solve_poly(_in), Affine::rotation(_about). Golden bits were produced by a
//!     Python port; `cargo test` passed (69 tests) when the files were assembled.
//!   Task 2: added Orientation, orient2d (exact adaptive predicate), orientation,
//!     diff_of_products, Affine (compose, inverse, determinant sign, rect transform).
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
    /// use `orient2d` / `orientation` for decisions.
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

// ---------------------------------------------------------------------------
// Exact floating-point helpers (private). Error-free transformations after
// J. R. Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast
// Robust Geometric Predicates". They use only IEEE `+ - *` (no fused
// multiply-add, no libm), so results are bit-identical on native and WASM.
// ---------------------------------------------------------------------------

/// 2^27 + 1, the Dekker splitting constant for 53-bit mantissas.
const SPLITTER: f64 = 134217729.0;
/// 2^-53, half an ulp of 1.0.
const HALF_ULP: f64 = 1.1102230246251565e-16;
/// Shewchuk's static error bound factor for the orientation determinant filter.
const CCW_ERR_BOUND_A: f64 = (3.0 + 16.0 * HALF_ULP) * HALF_ULP;
/// 2^100: above this largest |coordinate| `orient2d` rescales by a power of two.
const SCALE_HI: f64 = ((1u64 << 50) as f64) * ((1u64 << 50) as f64);
/// 2^-100: below this (but non-zero) `orient2d` rescales by a power of two.
const SCALE_LO: f64 = 1.0 / SCALE_HI;
/// Inputs larger than this skip the compensated path of `diff_of_products`.
const PRODUCT_LIMIT: f64 = 1e150;

/// Exact sum: returns `(x, y)` with `x = fl(a + b)` and `a + b = x + y` exactly.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let bv = x - a;
    let av = x - bv;
    let br = b - bv;
    let ar = a - av;
    (x, ar + br)
}

/// Exact difference: returns `(x, y)` with `x = fl(a - b)` and `a - b = x + y` exactly.
#[inline]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let x = a - b;
    let bv = a - x;
    let av = x + bv;
    let br = bv - b;
    let ar = a - av;
    (x, ar + br)
}

/// Dekker split: `a = hi + lo` exactly, each part with at most 26 significant bits.
/// Requires `|a| < 2^996` (no overflow in the scaled copy).
#[inline]
fn split(a: f64) -> (f64, f64) {
    let c = SPLITTER * a;
    let abig = c - a;
    let hi = c - abig;
    (hi, a - hi)
}

/// Exact product: returns `(x, y)` with `x = fl(a * b)` and `a * b = x + y` exactly,
/// provided there is no overflow or underflow.
#[inline]
fn two_product(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    let (ahi, alo) = split(a);
    let (bhi, blo) = split(b);
    let err1 = x - ahi * bhi;
    let err2 = err1 - alo * bhi;
    let err3 = err2 - ahi * blo;
    (x, alo * blo - err3)
}

/// Add `b` to the non-overlapping expansion `e[..*n]` (increasing magnitude),
/// dropping zero components. Exact. The expansion grows by at most one
/// component; `e` must have room for `*n + 1` entries.
fn grow_expansion(e: &mut [f64; 18], n: &mut usize, b: f64) {
    let mut q = b;
    let mut j = 0usize;
    for i in 0..*n {
        let (s, h) = two_sum(q, e[i]);
        q = s;
        if h != 0.0 {
            // `j <= i`, and `e[i]` has already been read, so in-place is safe.
            e[j] = h;
            j += 1;
        }
    }
    if q != 0.0 {
        e[j] = q;
        j += 1;
    }
    *n = j;
}

/// `2^k` for `k` in `-1022..=1023`, built from the exponent bits (exact, no libm).
#[inline]
fn pow2(k: i32) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// Orientation determinant with a fast filter and an exact fallback.
/// Requires finite input whose differences and products neither overflow nor
/// underflow (the caller rescales).
fn orient2d_core(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    let detleft = (a.x - c.x) * (b.y - c.y);
    let detright = (a.y - c.y) * (b.x - c.x);
    let det = detleft - detright;
    let detsum;
    if detleft > 0.0 {
        if detright <= 0.0 {
            return det;
        }
        detsum = detleft + detright;
    } else if detleft < 0.0 {
        if detright >= 0.0 {
            return det;
        }
        detsum = -detleft - detright;
    } else {
        return det;
    }
    let errbound = CCW_ERR_BOUND_A * detsum;
    if det >= errbound || -det >= errbound {
        return det;
    }
    orient2d_exact(a, b, c)
}

/// Exact evaluation of `(a-c) x (b-c)` as a floating-point expansion; returns
/// its largest component, which carries the exact sign (0.0 if exactly zero).
fn orient2d_exact(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    let (acx1, acx0) = two_diff(a.x, c.x);
    let (bcy1, bcy0) = two_diff(b.y, c.y);
    let (acy1, acy0) = two_diff(a.y, c.y);
    let (bcx1, bcx0) = two_diff(b.x, c.x);
    let mut e = [0.0f64; 18];
    let mut n = 0usize;
    for &(p, q) in [(acx1, bcy1), (acx1, bcy0), (acx0, bcy1), (acx0, bcy0)].iter() {
        let (hi, lo) = two_product(p, q);
        grow_expansion(&mut e, &mut n, hi);
        grow_expansion(&mut e, &mut n, lo);
    }
    for &(p, q) in [(acy1, bcx1), (acy1, bcx0), (acy0, bcx1), (acy0, bcx0)].iter() {
        let (hi, lo) = two_product(p, q);
        grow_expansion(&mut e, &mut n, -hi);
        grow_expansion(&mut e, &mut n, -lo);
    }
    if n == 0 {
        0.0
    } else {
        e[n - 1]
    }
}

/// Result of an orientation test of three points (y axis up).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Orientation {
    /// The points turn clockwise (right turn).
    Clockwise,
    /// The points are exactly collinear (including any coincident points).
    Collinear,
    /// The points turn counter-clockwise (left turn).
    CounterClockwise,
}

impl Orientation {
    /// `-1` for `Clockwise`, `0` for `Collinear`, `1` for `CounterClockwise`.
    #[inline]
    pub fn sign(self) -> i32 {
        match self {
            Orientation::Clockwise => -1,
            Orientation::Collinear => 0,
            Orientation::CounterClockwise => 1,
        }
    }

    /// The opposite turn direction; `Collinear` stays `Collinear`.
    #[inline]
    pub fn reversed(self) -> Orientation {
        match self {
            Orientation::Clockwise => Orientation::CounterClockwise,
            Orientation::Collinear => Orientation::Collinear,
            Orientation::CounterClockwise => Orientation::Clockwise,
        }
    }
}

/// Robust orientation predicate. Units: points (result in square points).
/// Tolerance: none, the SIGN is exact for the given `f64` inputs.
/// Returns a value that is `> 0` if `a, b, c` turn counter-clockwise (`c` is
/// left of the directed line `a -> b`, y up), `< 0` if clockwise, and exactly
/// `0.0` if the three points are exactly collinear. This is the sign of
/// `(a - c) x (b - c)` evaluated with exact arithmetic (adaptive: a cheap
/// filter first, an exact expansion only for near-degenerate input).
///
/// The magnitude is approximate, and saturates at `f64::MAX` or the smallest
/// subnormal when the true value is out of range; never rely on it for
/// decisions. Returns NaN if any coordinate is NaN or infinite.
/// Huge or tiny inputs are rescaled by a power of two (exact), so they cannot
/// overflow. The sign is exact as long as every non-zero coordinate has
/// magnitude at least about 2^-400 times the largest |coordinate| (so no
/// intermediate product underflows). It never panics or hangs.
/// Fill rule: not applicable.
pub fn orient2d(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    if !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return f64::NAN;
    }
    let m = max_f64(
        max_f64(max_f64(a.x.abs(), a.y.abs()), max_f64(b.x.abs(), b.y.abs())),
        max_f64(c.x.abs(), c.y.abs()),
    );
    if m > SCALE_HI || (m > 0.0 && m < SCALE_LO) {
        let bits = m.to_bits();
        let ef = ((bits >> 52) & 0x7ff) as i32;
        let e = if ef == 0 { -1022 } else { ef - 1023 };
        let k = (-e).max(-1022).min(1022);
        let s = pow2(k);
        let v = orient2d_core(a * s, b * s, c * s);
        let u = pow2(-k);
        let mut r = v * u * u;
        if r == 0.0 && v != 0.0 {
            r = f64::from_bits(1).copysign(v);
        } else if r.is_infinite() {
            r = f64::MAX.copysign(v);
        }
        r
    } else {
        orient2d_core(a, b, c)
    }
}

/// Exact orientation of the triangle `a, b, c` (see `orient2d`). Units: points.
/// `None` if any coordinate is NaN or infinite.
pub fn orientation(a: Vec2, b: Vec2, c: Vec2) -> Option<Orientation> {
    let d = orient2d(a, b, c);
    if d.is_nan() {
        None
    } else if d > 0.0 {
        Some(Orientation::CounterClockwise)
    } else if d < 0.0 {
        Some(Orientation::Clockwise)
    } else {
        Some(Orientation::Collinear)
    }
}

/// `a*b - c*d` with the products computed exactly (no cancellation error).
/// Result is within a few ulps of the true value; it is exact when the true
/// value is exactly representable. Unitless. If any input is not finite or has
/// magnitude above 1e150, the plain formula is used (may give inf or NaN);
/// very small inputs whose product tails underflow lose that accuracy.
pub fn diff_of_products(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let ok = |x: f64| x.is_finite() && x.abs() <= PRODUCT_LIMIT;
    if !(ok(a) && ok(b) && ok(c) && ok(d)) {
        return a * b - c * d;
    }
    let (p, pe) = two_product(a, b);
    let (q, qe) = two_product(c, d);
    let (s, se) = two_diff(p, q);
    s + (se + (pe - qe))
}

// ---------------------------------------------------------------------------
// Affine transform
// ---------------------------------------------------------------------------

/// 2D affine transform in the PDF/SVG matrix layout `[a b c d e f]`:
/// `x' = a*x + c*y + e`, `y' = b*x + d*y + f`. Units: `e`, `f` in points; the
/// others are unitless. Axes: x right, y up, so a positive rotation is
/// counter-clockwise. `==` is exact. `Default` is the identity.
///
/// Composition: `m.then(&n)` applies `m` first, then `n`. The operator form is
/// the matrix product: `(n * m).apply(p) == n.apply(m.apply(p))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Default for Affine {
    #[inline]
    fn default() -> Affine {
        Affine::IDENTITY
    }
}

impl Affine {
    /// The identity transform.
    pub const IDENTITY: Affine = Affine { a: 1.0, b: 0.0, c: 0.0, d: 1.0, e: 0.0, f: 0.0 };

    /// Transform from its six coefficients `[a b c d e f]`.
    #[inline]
    pub const fn new(a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) -> Affine {
        Affine { a, b, c, d, e, f }
    }

    /// Translation by `v` points.
    #[inline]
    pub const fn translation(v: Vec2) -> Affine {
        Affine { a: 1.0, b: 0.0, c: 0.0, d: 1.0, e: v.x, f: v.y }
    }

    /// Scale about the origin. Negative factors mirror. Not validated: zero or
    /// non-finite factors give a singular or non-finite transform.
    #[inline]
    pub const fn scale(sx: f64, sy: f64) -> Affine {
        Affine { a: sx, b: 0.0, c: 0.0, d: sy, e: 0.0, f: 0.0 }
    }

    /// Scale about the point `center` (points): `center` stays fixed.
    #[inline]
    pub fn scale_about(sx: f64, sy: f64, center: Vec2) -> Affine {
        Affine::new(sx, 0.0, 0.0, sy, center.x - sx * center.x, center.y - sy * center.y)
    }

    /// Shear: `x' = x + kx*y`, `y' = y + ky*x` (factors, not angles).
    #[inline]
    pub const fn shear(kx: f64, ky: f64) -> Affine {
        Affine { a: 1.0, b: ky, c: kx, d: 1.0, e: 0.0, f: 0.0 }
    }

    /// Rotation about the origin given `cos` and `sin` of the angle
    /// (counter-clockwise, y up). The pair is normalized to unit length, so it
    /// may be approximate. `None` if it is zero-length or not finite. No trig
    /// is used here; see `rotation` for an angle in radians.
    pub fn rotation_cos_sin(cos: f64, sin: f64) -> Option<Affine> {
        let len = hypot(cos, sin);
        if !len.is_finite() || len <= 0.0 {
            return None;
        }
        let (c, s) = (cos / len, sin / len);
        if !(c.is_finite() && s.is_finite()) {
            return None;
        }
        Some(Affine::new(c, s, -s, c, 0.0, 0.0))
    }

    /// Rotation about `center` (points); see `rotation_cos_sin`. `center`
    /// stays fixed up to rounding.
    pub fn rotation_about_cos_sin(cos: f64, sin: f64, center: Vec2) -> Option<Affine> {
        let r = Affine::rotation_cos_sin(cos, sin)?;
        let t = Affine::translation(-center).then(&r).then(&Affine::translation(center));
        if t.is_finite() {
            Some(t)
        } else {
            None
        }
    }

    /// Rotation about the origin by `angle` radians (counter-clockwise, y up), using
    /// the deterministic `sin_cos`. `None` if `angle` is NaN, infinite or
    /// `|angle| > TRIG_MAX_ARG`.
    pub fn rotation(angle: f64) -> Option<Affine> {
        let (s, c) = sin_cos(angle);
        Affine::rotation_cos_sin(c, s)
    }

    /// Rotation by `angle` radians about `center` (points); see `rotation`.
    pub fn rotation_about(angle: f64, center: Vec2) -> Option<Affine> {
        let (s, c) = sin_cos(angle);
        Affine::rotation_about_cos_sin(c, s, center)
    }

    /// Transform a point (translation applies). Units: points.
    #[inline]
    pub fn apply(&self, p: Vec2) -> Vec2 {
        Vec2::new(self.a * p.x + self.c * p.y + self.e, self.b * p.x + self.d * p.y + self.f)
    }

    /// Transform a direction or offset: the linear part only, no translation.
    #[inline]
    pub fn apply_vector(&self, v: Vec2) -> Vec2 {
        Vec2::new(self.a * v.x + self.c * v.y, self.b * v.x + self.d * v.y)
    }

    /// Compose: the result applies `self` first, then `next`.
    pub fn then(&self, next: &Affine) -> Affine {
        Affine {
            a: next.a * self.a + next.c * self.b,
            b: next.b * self.a + next.d * self.b,
            c: next.a * self.c + next.c * self.d,
            d: next.b * self.c + next.d * self.d,
            e: next.a * self.e + next.c * self.f + next.e,
            f: next.b * self.e + next.d * self.f + next.f,
        }
    }

    /// Determinant of the linear part `a*d - b*c` (unitless), computed with
    /// exact products (see `diff_of_products`). Negative means the transform
    /// mirrors (reverses orientation).
    #[inline]
    pub fn determinant(&self) -> f64 {
        diff_of_products(self.a, self.d, self.b, self.c)
    }

    /// Exact sign of the determinant: `Some(-1)`, `Some(0)` (exactly singular)
    /// or `Some(1)`. `None` if any coefficient is not finite.
    pub fn determinant_sign(&self) -> Option<i32> {
        if !self.is_finite() {
            return None;
        }
        // (a, b) x (c, d) = a*d - b*c, the orientation of (a,b), (c,d), origin.
        let o = orient2d(Vec2::new(self.a, self.b), Vec2::new(self.c, self.d), Vec2::ZERO);
        if o > 0.0 {
            Some(1)
        } else if o < 0.0 {
            Some(-1)
        } else {
            Some(0)
        }
    }

    /// True if the transform mirrors (exact determinant `< 0`); false for
    /// non-finite coefficients.
    #[inline]
    pub fn is_orientation_reversing(&self) -> bool {
        self.determinant_sign() == Some(-1)
    }

    /// Inverse transform, or `None` if the matrix is exactly singular, has a
    /// non-finite coefficient, its determinant overflows or underflows to a
    /// non-finite or zero `f64`, or an inverse entry is not finite.
    /// Near-singular but invertible matrices return `Some` with large entries.
    pub fn inverse(&self) -> Option<Affine> {
        match self.determinant_sign() {
            Some(1) | Some(-1) => {}
            _ => return None,
        }
        let det = self.determinant();
        if det == 0.0 || !det.is_finite() {
            return None;
        }
        let r = Affine {
            a: self.d / det,
            b: -self.b / det,
            c: -self.c / det,
            d: self.a / det,
            e: diff_of_products(self.c, self.f, self.d, self.e) / det,
            f: diff_of_products(self.b, self.e, self.a, self.f) / det,
        };
        if r.is_finite() {
            Some(r)
        } else {
            None
        }
    }

    /// True if `inverse()` would return `Some`.
    #[inline]
    pub fn is_invertible(&self) -> bool {
        self.inverse().is_some()
    }

    /// True if all six coefficients are finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.a.is_finite()
            && self.b.is_finite()
            && self.c.is_finite()
            && self.d.is_finite()
            && self.e.is_finite()
            && self.f.is_finite()
    }

    /// True if exactly the identity (`==` on all coefficients).
    #[inline]
    pub fn is_identity(&self) -> bool {
        *self == Affine::IDENTITY
    }

    /// The translation part `(e, f)` in points.
    #[inline]
    pub fn translation_part(&self) -> Vec2 {
        Vec2::new(self.e, self.f)
    }

    /// Coefficient-wise `approx_eq` with an absolute tolerance.
    pub fn approx_eq(&self, o: &Affine, abs_tol: f64) -> bool {
        approx_eq(self.a, o.a, abs_tol)
            && approx_eq(self.b, o.b, abs_tol)
            && approx_eq(self.c, o.c, abs_tol)
            && approx_eq(self.d, o.d, abs_tol)
            && approx_eq(self.e, o.e, abs_tol)
            && approx_eq(self.f, o.f, abs_tol)
    }

    /// Coefficients as `[a, b, c, d, e, f]` (flat buffer layout for the C ABI).
    #[inline]
    pub fn to_array(&self) -> [f64; 6] {
        [self.a, self.b, self.c, self.d, self.e, self.f]
    }

    /// Transform from `[a, b, c, d, e, f]`.
    #[inline]
    pub fn from_array(m: [f64; 6]) -> Affine {
        Affine::new(m[0], m[1], m[2], m[3], m[4], m[5])
    }

    /// Transform from a slice of exactly 6 values `[a, b, c, d, e, f]`;
    /// `None` for any other length. Values are not checked for finiteness.
    pub fn from_slice(m: &[f64]) -> Option<Affine> {
        if m.len() != 6 {
            return None;
        }
        Some(Affine::new(m[0], m[1], m[2], m[3], m[4], m[5]))
    }

    /// Axis-aligned bounds of the transformed rect (points). The result is
    /// `Rect::EMPTY` if `r` is empty or any transformed corner is not finite
    /// (for example an infinite rect under a scale that produces NaN).
    pub fn transform_rect(&self, r: &Rect) -> Rect {
        if r.is_empty() {
            return Rect::EMPTY;
        }
        let corners = [
            Vec2::new(r.min.x, r.min.y),
            Vec2::new(r.max.x, r.min.y),
            Vec2::new(r.max.x, r.max.y),
            Vec2::new(r.min.x, r.max.y),
        ];
        let mut out = Rect::EMPTY;
        for &p in corners.iter() {
            let q = self.apply(p);
            if !q.is_finite() {
                return Rect::EMPTY;
            }
            out.include_point(q);
        }
        out
    }
}

/// Matrix product: `(n * m).apply(p) == n.apply(m.apply(p))` (`m` acts first).
impl Mul<Affine> for Affine {
    type Output = Affine;
    #[inline]
    fn mul(self, rhs: Affine) -> Affine {
        rhs.then(&self)
    }
}

/// `m * p` is `m.apply(p)`.
impl Mul<Vec2> for Affine {
    type Output = Vec2;
    #[inline]
    fn mul(self, p: Vec2) -> Vec2 {
        self.apply(p)
    }
}

// ---------------------------------------------------------------------------
// Task 3: deterministic elementary functions (no libm)
//
// Everything below uses only IEEE `+ - * /`, `sqrt`, `floor` and bit
// manipulation, which are exactly rounded or exact on native and WASM, so
// results are bit-identical on every device (unlike `f64::sin` and friends,
// which call the platform libm). Accuracy is about 1-2 ulp unless noted.
// ---------------------------------------------------------------------------

/// pi (radians).
pub const PI: f64 = core::f64::consts::PI;
/// pi / 2 (radians).
pub const FRAC_PI_2: f64 = core::f64::consts::FRAC_PI_2;
/// 2 * pi (radians).
pub const TAU: f64 = core::f64::consts::TAU;
/// `sin`, `cos` and `sin_cos` return NaN when `|x|` is larger than this (radians).
/// Angles that large carry no meaning for artwork and would need a slow exact reduction.
pub const TRIG_MAX_ARG: f64 = 1e8;

/// pi - PI (the part of pi that `PI` cannot hold).
const PI_LO: f64 = 1.2246467991473532e-16;
/// pi/2 - FRAC_PI_2.
const FRAC_PI_2_LO: f64 = 6.123233995736766e-17;
const FRAC_PI_4: f64 = core::f64::consts::FRAC_PI_4;
/// 2 / pi.
const FRAC_2_PI: f64 = 0.6366197723675814;
/// Below this |angle| (2^-27) `sin x == x` and `cos x == 1` to full precision.
const TINY_ANGLE: f64 = 7.450580596923828e-9;
/// pi/2 as a sum of five 24-bit pieces plus a tail, so `n * piece` is exact for
/// `n < 2^29` (Cody-Waite reduction).
const PIO2_PARTS: [f64; 6] = [
    1.570796251296997,
    7.549789415861596e-08,
    5.390302529957765e-15,
    3.282003415807913e-22,
    1.270655753080676e-29,
    1.2293331171481208e-36,
];
/// sin r = r + r*z*P(z), z = r^2, for |r| <= ~0.8 (Taylor, terms to r^21).
const SIN_C: [f64; 10] = [
    -0.16666666666666666,
    0.008333333333333333,
    -0.0001984126984126984,
    2.7557319223985893e-06,
    -2.505210838544172e-08,
    1.6059043836821613e-10,
    -7.647163731819816e-13,
    2.8114572543455206e-15,
    -8.22063524662433e-18,
    1.9572941063391263e-20,
];
/// cos r = 1 + z*P(z) (Taylor, terms to r^22).
const COS_C: [f64; 11] = [
    -0.5,
    0.041666666666666664,
    -0.001388888888888889,
    2.48015873015873e-05,
    -2.755731922398589e-07,
    2.08767569878681e-09,
    -1.1470745597729725e-11,
    4.779477332387385e-14,
    -1.5619206968586225e-16,
    4.110317623312165e-19,
    -8.896791392450574e-22,
];
/// atan t = t * sum (-1)^k t^(2k) / (2k+1), for |t| <= tan(pi/16).
const ATAN_C: [f64; 14] = [
    1.0,
    -0.3333333333333333,
    0.2,
    -0.14285714285714285,
    0.1111111111111111,
    -0.09090909090909091,
    0.07692307692307693,
    -0.06666666666666667,
    0.058823529411764705,
    -0.05263157894736842,
    0.047619047619047616,
    -0.043478260869565216,
    0.04,
    -0.037037037037037035,
];
/// ln m = 2 s * sum s^(2k) / (2k+1), s = (m-1)/(m+1), m in [1/sqrt2, sqrt2].
const LN_C: [f64; 14] = [
    1.0,
    0.3333333333333333,
    0.2,
    0.14285714285714285,
    0.1111111111111111,
    0.09090909090909091,
    0.07692307692307693,
    0.06666666666666667,
    0.058823529411764705,
    0.05263157894736842,
    0.047619047619047616,
    0.043478260869565216,
    0.04,
    0.037037037037037035,
];
/// exp r = sum r^k / k!, |r| <= ~0.35.
const EXP_C: [f64; 17] = [
    1.0,
    1.0,
    0.5,
    0.16666666666666666,
    0.041666666666666664,
    0.008333333333333333,
    0.001388888888888889,
    0.0001984126984126984,
    2.48015873015873e-05,
    2.7557319223985893e-06,
    2.755731922398589e-07,
    2.505210838544172e-08,
    2.08767569878681e-09,
    1.6059043836821613e-10,
    1.1470745597729725e-11,
    7.647163731819816e-13,
    4.779477332387385e-14,
];
/// ln 2 truncated to 40 bits (so `k * LN2_HI` is exact for |k| < 2^13) and the remainder.
const LN2_HI: f64 = 0.6931471805592082;
const LN2_LO: f64 = 7.371002565167799e-13;
const INV_LN2: f64 = 1.4426950408889634;
/// `exp` overflows above / underflows to 0 below these.
const EXP_MAX: f64 = 709.782712893384;
const EXP_MIN: f64 = -745.1332191019412;

/// `v * 2^k` without overflowing the intermediate power of two. Any `k` is
/// accepted (clamped to +-2200, far beyond the f64 range).
fn scale_pow2(v: f64, k: i32) -> f64 {
    let mut k = k.max(-2200).min(2200);
    let mut v = v;
    while k > 1023 {
        v *= pow2(1023);
        k -= 1023;
    }
    while k < -1022 {
        v *= pow2(-1022);
        k += 1022;
    }
    v * pow2(k)
}

/// `floor(log2(m))` for finite `m > 0` (subnormals included).
fn exponent_of(m: f64) -> i32 {
    if m < f64::MIN_POSITIVE {
        (((m * pow2(54)).to_bits() >> 52) & 0x7ff) as i32 - 1023 - 54
    } else {
        ((m.to_bits() >> 52) & 0x7ff) as i32 - 1023
    }
}

/// Reduce `x` (finite, `|x| <= TRIG_MAX_ARG`) to `r` with `x = r + q*pi/2 (+ 2pi*k)`,
/// `|r| <= ~pi/4 + 1e-7`, and the quadrant `q` in 0..=3.
fn reduce_pio2(x: f64) -> (f64, usize) {
    if x.abs() <= FRAC_PI_4 {
        return (x, 0);
    }
    let nf = (x * FRAC_2_PI + 0.5).floor();
    let mut r = x;
    for &p in PIO2_PARTS.iter() {
        r -= nf * p;
    }
    (r, (nf as i64).rem_euclid(4) as usize)
}

fn kernel_sin(r: f64) -> f64 {
    if r.abs() < TINY_ANGLE {
        return r;
    }
    let z = r * r;
    let mut p = 0.0;
    for &c in SIN_C.iter().rev() {
        p = p * z + c;
    }
    r + r * z * p
}

fn kernel_cos(r: f64) -> f64 {
    if r.abs() < TINY_ANGLE {
        return 1.0;
    }
    let z = r * r;
    let mut p = 0.0;
    for &c in COS_C.iter().rev() {
        p = p * z + c;
    }
    1.0 + z * p
}

/// Sine of `x` radians. Deterministic (no libm), accurate to about 1 ulp.
/// NaN if `x` is NaN, infinite or `|x| > TRIG_MAX_ARG`. `sin(-0.0) = -0.0`.
pub fn sin(x: f64) -> f64 {
    if !x.is_finite() || x.abs() > TRIG_MAX_ARG {
        return f64::NAN;
    }
    let (r, q) = reduce_pio2(x);
    match q {
        0 => kernel_sin(r),
        1 => kernel_cos(r),
        2 => -kernel_sin(r),
        _ => -kernel_cos(r),
    }
}

/// Cosine of `x` radians; same accuracy and domain as `sin`.
pub fn cos(x: f64) -> f64 {
    if !x.is_finite() || x.abs() > TRIG_MAX_ARG {
        return f64::NAN;
    }
    let (r, q) = reduce_pio2(x);
    match q {
        0 => kernel_cos(r),
        1 => -kernel_sin(r),
        2 => -kernel_cos(r),
        _ => kernel_sin(r),
    }
}

/// `(sin x, cos x)` with one argument reduction; same results as `sin` and `cos`.
pub fn sin_cos(x: f64) -> (f64, f64) {
    if !x.is_finite() || x.abs() > TRIG_MAX_ARG {
        return (f64::NAN, f64::NAN);
    }
    let (r, q) = reduce_pio2(x);
    let (s, c) = (kernel_sin(r), kernel_cos(r));
    match q {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// atan of `a` for `0 <= a <= 1`: two half-angle steps, then a short series.
fn atan_unit(a: f64) -> f64 {
    let t = a / (1.0 + (1.0 + a * a).sqrt());
    let t = t / (1.0 + (1.0 + t * t).sqrt());
    let z = t * t;
    let mut p = 0.0;
    for &c in ATAN_C.iter().rev() {
        p = p * z + c;
    }
    4.0 * (t * p)
}

/// Arc tangent in radians, range `[-pi/2, pi/2]`. NaN gives NaN; `atan(+-inf) = +-pi/2`.
/// Deterministic, accurate to a few ulp.
pub fn atan(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let a = x.abs();
    let r = if a > 1.0 {
        if a.is_infinite() {
            FRAC_PI_2
        } else {
            (FRAC_PI_2 - atan_unit(1.0 / a)) + FRAC_PI_2_LO
        }
    } else {
        atan_unit(a)
    };
    r.copysign(x)
}

/// Angle in radians of the point `(x, y)` from the positive x axis (y up),
/// range `[-pi, pi]`, counter-clockwise positive. C99 special cases:
/// `atan2(+-0, +x) = +-0`, `atan2(+-0, -x) = +-pi`, `atan2(y, +-0) = +-pi/2`,
/// infinities give multiples of pi/4, any NaN gives NaN. Deterministic.
pub fn atan2(y: f64, x: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if y == 0.0 {
        return if x.is_sign_positive() { y } else { PI.copysign(y) };
    }
    if x == 0.0 {
        return FRAC_PI_2.copysign(y);
    }
    let ax = x.abs();
    let ay = y.abs();
    if ax.is_infinite() {
        if ay.is_infinite() {
            let r = if x > 0.0 { 0.25 * PI } else { 0.75 * PI };
            return r.copysign(y);
        }
        return (if x > 0.0 { 0.0f64 } else { PI }).copysign(y);
    }
    if ay.is_infinite() {
        return FRAC_PI_2.copysign(y);
    }
    let mut t = if ay <= ax {
        atan_unit(ay / ax)
    } else {
        (FRAC_PI_2 - atan_unit(ax / ay)) + FRAC_PI_2_LO
    };
    if x < 0.0 {
        t = (PI - t) + PI_LO;
    }
    t.copysign(y)
}

/// `e^x`. Deterministic, relative error about 1e-16. `+inf` above ~709.78,
/// 0 below ~-745.13 (gradual underflow in between), NaN gives NaN.
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > EXP_MAX {
        return f64::INFINITY;
    }
    if x < EXP_MIN {
        return 0.0;
    }
    let k = (x * INV_LN2 + 0.5).floor();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut p = 0.0;
    for &c in EXP_C.iter().rev() {
        p = p * r + c;
    }
    scale_pow2(p, k as i32)
}

/// Natural logarithm. Deterministic, relative error about 1e-15 (accurate near 1).
/// `ln(0) = -inf` (either zero), `ln(x < 0) = NaN`, `ln(+inf) = +inf`, NaN gives NaN.
pub fn ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return x;
    }
    let mut x = x;
    let mut e: i32 = 0;
    if x < f64::MIN_POSITIVE {
        x *= pow2(54);
        e = -54;
    }
    let b = x.to_bits();
    let mut ex = ((b >> 52) & 0x7ff) as i32 - 1023;
    let mut m = f64::from_bits((b & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        ex += 1;
    }
    let ef = (e + ex) as f64;
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let mut p = 0.0;
    for &c in LN_C.iter().rev() {
        p = p * z + c;
    }
    ef * LN2_HI + (ef * LN2_LO + 2.0 * s * p)
}

/// `x^n` by repeated squaring for a small `n`.
fn powi_small(x: f64, n: u32) -> f64 {
    let mut r = 1.0;
    let mut b = x;
    let mut n = n;
    while n > 0 {
        if n & 1 == 1 {
            r *= b;
        }
        n >>= 1;
        if n > 0 {
            b *= b;
        }
    }
    r
}

/// `x^y`, deterministic (no libm). C99 special cases: `pow(x, 0) = 1` and
/// `pow(1, y) = 1` even for NaN; a negative `x` with a non-integer `y` is NaN;
/// `pow(+-0, y<0) = +inf` (`-inf` for odd integer `y` and `-0`); infinities follow C99.
/// Accuracy: integer `|y| <= 16` about 1e-15 relative; otherwise about
/// `1e-16 * (1 + |y * ln|x||)` relative (so up to ~1e-13 near overflow).
/// The overflow edge is fuzzy by a few ulps of `y * ln|x|`.
pub fn pow(x: f64, y: f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let y_int = y.is_finite() && y == y.floor();
    let y_odd = y_int && y.abs() < 9007199254740992.0 && ((y as i64) & 1) == 1;
    if y.is_infinite() {
        let ax = x.abs();
        if ax == 1.0 {
            return 1.0;
        }
        return if (ax > 1.0) == (y > 0.0) { f64::INFINITY } else { 0.0 };
    }
    if x == 0.0 {
        let neg_odd = x.is_sign_negative() && y_odd;
        return if y > 0.0 {
            if neg_odd { -0.0 } else { 0.0 }
        } else if neg_odd {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if x.is_infinite() {
        return if x > 0.0 {
            if y > 0.0 { f64::INFINITY } else { 0.0 }
        } else if y > 0.0 {
            if y_odd { f64::NEG_INFINITY } else { f64::INFINITY }
        } else if y_odd {
            -0.0
        } else {
            0.0
        };
    }
    if x < 0.0 && !y_int {
        return f64::NAN;
    }
    let ax = x.abs();
    let r = if y_int && y.abs() <= 16.0 {
        let n = y.abs() as u32;
        let r = powi_small(ax, n);
        if y > 0.0 {
            r
        } else if r != 0.0 && r.is_finite() {
            1.0 / r
        } else {
            let inv = 1.0 / ax;
            if inv.is_finite() { powi_small(inv, n) } else { 0.0 }
        }
    } else {
        exp(y * ln(ax))
    };
    if x < 0.0 && y_odd {
        -r
    } else {
        r
    }
}

// ---------------------------------------------------------------------------
// Task 3: real roots of polynomials
//
// Method: the real roots of a polynomial lie between consecutive roots of its
// derivative, where it is monotonic. So the derivative's roots (found
// recursively, closed form for degree <= 2) split the interval into monotonic
// pieces, and each sign change is bracketed and bisected on the bit patterns of
// the doubles (at most ~64 steps, any exponent range). No allocation, no
// iteration limits that can fail, deterministic.
// ---------------------------------------------------------------------------

/// Highest polynomial degree the solvers accept.
pub const MAX_POLY_DEGREE: usize = 8;

/// A small fixed-capacity list of real roots, sorted ascending, without
/// duplicates. Capacity `MAX_POLY_DEGREE`, so it never allocates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Roots {
    r: [f64; MAX_POLY_DEGREE],
    n: usize,
}

impl Roots {
    /// No roots.
    pub const EMPTY: Roots = Roots { r: [0.0; MAX_POLY_DEGREE], n: 0 };

    /// The roots, ascending.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.r[..self.n]
    }

    /// Number of roots.
    #[inline]
    pub fn len(&self) -> usize {
        self.n
    }

    /// True if there are no roots.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    fn push(&mut self, v: f64) {
        if self.n < MAX_POLY_DEGREE {
            self.r[self.n] = v;
            self.n += 1;
        }
    }
}

fn sgn(v: f64) -> i32 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

/// Horner evaluation of `c[0] + c[1] x + ...`.
fn horner(c: &[f64], x: f64) -> f64 {
    let mut r = 0.0;
    for &a in c.iter().rev() {
        r = r * x + a;
    }
    r
}

/// Horner value and `sum |c_k| |x|^k` (the rounding-error scale).
fn horner_bound(c: &[f64], x: f64) -> (f64, f64) {
    let ax = x.abs();
    let mut r = 0.0;
    let mut s = 0.0;
    for &a in c.iter().rev() {
        r = r * x + a;
        s = s * ax + a.abs();
    }
    (r, s)
}

/// Bisect `f(sg * t)` over `t` in `[lo, hi]` (`0 <= lo < hi`, both `+0.0` or
/// positive) on the bit patterns; `lo_neg` is whether `f` is negative at `lo`
/// (and the opposite sign at `hi`).
fn bisect_pos(c: &[f64], sg: f64, lo: f64, hi: f64, lo_neg: bool) -> f64 {
    let mut ilo = lo.to_bits();
    let mut ihi = hi.to_bits();
    while ihi.saturating_sub(ilo) > 1 {
        let im = ilo + (ihi - ilo) / 2;
        let t = f64::from_bits(im);
        let ft = horner(c, sg * t);
        if ft == 0.0 {
            return sg * t;
        }
        if (ft < 0.0) == lo_neg {
            ilo = im;
        } else {
            ihi = im;
        }
    }
    let a = f64::from_bits(ilo);
    let b = f64::from_bits(ihi);
    let fa = horner(c, sg * a).abs();
    let fb = horner(c, sg * b).abs();
    sg * (if fa <= fb { a } else { b })
}

/// Root of `c` in `(a, b)` where `fa = f(a)` is non-zero and `f(b)` is non-zero
/// with the opposite sign.
fn bisect_root(c: &[f64], a: f64, fa: f64, b: f64) -> f64 {
    if a < 0.0 && b > 0.0 {
        let f0 = c[0];
        if f0 == 0.0 {
            return 0.0;
        }
        if (f0 < 0.0) == (fa < 0.0) {
            return bisect_root(c, 0.0, f0, b);
        }
        return bisect_root(c, a, fa, 0.0);
    }
    if b <= 0.0 {
        return bisect_pos(c, -1.0, b.abs(), a.abs(), fa > 0.0);
    }
    bisect_pos(c, 1.0, a.abs(), b, fa < 0.0)
}

/// Real roots of `a x^2 + b x + c` (all coefficients finite, `a != 0`), ascending.
/// A discriminant within rounding noise of zero gives one (double) root.
fn quad_roots(a: f64, b: f64, c: f64) -> Roots {
    let mut out = Roots::EMPTY;
    if !(a.is_finite() && b.is_finite() && c.is_finite()) || a == 0.0 {
        return out;
    }
    let m = max_f64(a.abs(), max_f64(b.abs(), c.abs()));
    let e = exponent_of(m);
    let a = scale_pow2(a, -e);
    let b = scale_pow2(b, -e);
    let c = scale_pow2(c, -e);
    let sa = a.abs().sqrt();
    let sc = c.abs().sqrt();
    let s = max_f64(b.abs(), 2.0 * sa * sc);
    if s == 0.0 {
        out.push(0.0); // b == 0 and c == 0: x^2 = 0
        return out;
    }
    let d = if s >= 1e-140 {
        let disc = diff_of_products(b, b, 4.0 * a, c);
        let tol = 4.0 * f64::EPSILON * (b * b + (4.0 * a * c).abs());
        if disc < -tol {
            return out;
        }
        if disc <= tol {
            out.push(-b / (2.0 * a) + 0.0);
            return out;
        }
        disc.sqrt()
    } else {
        // b*b or 4ac would underflow: decide and take the square root in units of `s`.
        let u = (sa * sc) / s;
        let bs = b / s;
        let w = 4.0 * u * u;
        let disc = if (a < 0.0) != (c < 0.0) { bs * bs + w } else { bs * bs - w };
        let tol = 4.0 * f64::EPSILON * (bs * bs + w);
        if disc < -tol {
            return out;
        }
        if disc <= tol {
            out.push(-b / (2.0 * a) + 0.0);
            return out;
        }
        s * disc.sqrt()
    };
    let q = -0.5 * (b + d.copysign(b));
    let r1 = q / a;
    let r2 = c / q;
    let (lo, hi) = if r1 <= r2 { (r1, r2) } else { (r2, r1) };
    if lo.is_finite() {
        out.push(lo + 0.0);
    }
    if hi.is_finite() {
        out.push(hi + 0.0);
    }
    out
}

/// Real roots of `c` (ascending powers, finite) inside `[lo, hi]`, sorted.
fn roots_in(c: &[f64], lo: f64, hi: f64) -> Roots {
    let mut out = Roots::EMPTY;
    if !(lo <= hi) {
        return out;
    }
    let mut n = c.len();
    while n > 0 && c[n - 1] == 0.0 {
        n -= 1;
    }
    if n <= 1 || n > MAX_POLY_DEGREE + 1 {
        return out;
    }
    let c = &c[..n];
    let deg = n - 1;
    if deg == 1 {
        let r = -c[0] / c[1];
        if r >= lo && r <= hi {
            out.push(r + 0.0);
        }
        return out;
    }
    if deg == 2 {
        let q = quad_roots(c[2], c[1], c[0]);
        for &r in q.as_slice() {
            if r >= lo && r <= hi {
                out.push(r);
            }
        }
        return out;
    }
    // Critical points split [lo, hi] into monotonic pieces.
    let mut d = [0.0f64; MAX_POLY_DEGREE];
    for i in 0..deg {
        d[i] = c[i + 1] * ((i + 1) as f64);
    }
    let crit = roots_in(&d[..deg], lo, hi);
    let mut pts = [0.0f64; MAX_POLY_DEGREE + 2];
    let mut m = 0usize;
    pts[m] = lo;
    m += 1;
    for &x in crit.as_slice() {
        if x > lo && x < hi {
            pts[m] = x;
            m += 1;
        }
    }
    if hi > lo {
        pts[m] = hi;
        m += 1;
    }
    let mut fv = [0.0f64; MAX_POLY_DEGREE + 2];
    let mut ev = [0.0f64; MAX_POLY_DEGREE + 2];
    for i in 0..m {
        let (v, s) = horner_bound(c, pts[i]);
        if v.is_nan() {
            return out;
        }
        fv[i] = v;
        ev[i] = 8.0 * f64::EPSILON * s;
    }
    let mut found = [0.0f64; 2 * MAX_POLY_DEGREE + 4];
    let mut nf = 0usize;
    for i in 0..m {
        let s = sgn(fv[i]);
        if s == 0 {
            found[nf] = pts[i] + 0.0;
            nf += 1;
        } else if i > 0 && i + 1 < m && fv[i].is_finite() && fv[i].abs() <= ev[i] {
            // A local extremum that touches zero within rounding noise: a double root.
            if sgn(fv[i - 1]) * s >= 0 && sgn(fv[i + 1]) * s >= 0 {
                found[nf] = pts[i] + 0.0;
                nf += 1;
            }
        }
    }
    for i in 0..m.saturating_sub(1) {
        let s0 = sgn(fv[i]);
        let s1 = sgn(fv[i + 1]);
        if s0 != 0 && s1 != 0 && s0 != s1 {
            found[nf] = bisect_root(c, pts[i], fv[i], pts[i + 1]) + 0.0;
            nf += 1;
        }
    }
    // Sort (insertion) and drop duplicates.
    for i in 1..nf {
        let v = found[i];
        let mut j = i;
        while j > 0 && found[j - 1] > v {
            found[j] = found[j - 1];
            j -= 1;
        }
        found[j] = v;
    }
    let mut last = f64::NAN;
    for i in 0..nf {
        let r = found[i];
        if !last.is_nan() && (r - last).abs() <= 1e-14 * max_f64(1.0, r.abs()) {
            continue;
        }
        out.push(r);
        last = r;
    }
    out
}

/// Real roots of the polynomial `coeffs[0] + coeffs[1] x + coeffs[2] x^2 + ...`
/// (ascending powers, unitless) that lie in `[lo, hi]`; infinite bounds are allowed.
/// Returns the roots ascending, without duplicates, as a `Roots`.
///
/// `None` if a coefficient or bound is NaN or infinite (bounds may be infinite),
/// or the degree (after dropping exactly-zero leading coefficients) exceeds
/// `MAX_POLY_DEGREE`. The zero polynomial and non-zero constants have no roots
/// (`Some` empty). Tolerance: roots are located to the last bit or two of the
/// computed polynomial; a double root (a local extremum within rounding noise of
/// zero) is reported once, and roots closer than about 1e-8 (relative) of a
/// multiple root may merge. Roots outside `[lo, hi]` are not reported, so a
/// root a rounding error beyond a bound is missed. Fill rule: not applicable.
pub fn solve_poly_in(coeffs: &[f64], lo: f64, hi: f64) -> Option<Roots> {
    if lo.is_nan() || hi.is_nan() {
        return None;
    }
    let mut n = coeffs.len();
    if coeffs.iter().any(|v| !v.is_finite()) {
        return None;
    }
    while n > 0 && coeffs[n - 1] == 0.0 {
        n -= 1;
    }
    if n == 0 {
        return Some(Roots::EMPTY);
    }
    if n > MAX_POLY_DEGREE + 1 {
        return None;
    }
    // Roots do not depend on the overall scale: scale the largest coefficient into [1, 2).
    let mut m = 0.0f64;
    for &v in &coeffs[..n] {
        m = max_f64(m, v.abs());
    }
    let e = exponent_of(m);
    let mut c = [0.0f64; MAX_POLY_DEGREE + 1];
    for i in 0..n {
        c[i] = scale_pow2(coeffs[i], -e);
    }
    while n > 0 && c[n - 1] == 0.0 {
        n -= 1; // a tiny leading coefficient may have underflowed
    }
    if n <= 1 {
        return Some(Roots::EMPTY);
    }
    // Cauchy bound: every root has |r| < 1 + max |c_i / c_n|.
    let mut bound = 0.0f64;
    for i in 0..n - 1 {
        bound = max_f64(bound, (c[i] / c[n - 1]).abs());
    }
    let mut bound = 1.0 + bound;
    if !bound.is_finite() {
        bound = f64::MAX;
    }
    let lo = max_f64(lo, -bound);
    let hi = min_f64(hi, bound);
    Some(roots_in(&c[..n], lo, hi))
}

/// All real roots of the polynomial `coeffs[0] + coeffs[1] x + ...` (ascending
/// powers); see `solve_poly_in` for tolerance and the `None` cases.
pub fn solve_poly(coeffs: &[f64]) -> Option<Roots> {
    solve_poly_in(coeffs, f64::NEG_INFINITY, f64::INFINITY)
}

/// Real roots of `a x^2 + b x + c = 0`, ascending, distinct. `a == 0` falls back to
/// the linear equation; all-zero or non-finite coefficients give no roots. Uses the
/// cancellation-free formula and an exact-product discriminant; a discriminant
/// within rounding noise of zero gives one double root. Roots that overflow `f64`
/// are dropped. Unitless.
pub fn solve_quadratic(a: f64, b: f64, c: f64) -> Roots {
    if !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return Roots::EMPTY;
    }
    if a == 0.0 {
        let mut out = Roots::EMPTY;
        if b != 0.0 {
            let r = -c / b;
            if r.is_finite() {
                out.push(r + 0.0);
            }
        }
        return out;
    }
    quad_roots(a, b, c)
}

/// Real roots of `a x^3 + b x^2 + c x + d = 0`, ascending, distinct (see `solve_poly`
/// for the method and tolerance; a leading zero lowers the degree).
pub fn solve_cubic(a: f64, b: f64, c: f64, d: f64) -> Roots {
    solve_poly(&[d, c, b, a]).unwrap_or(Roots::EMPTY)
}

/// Real roots of `a x^4 + b x^3 + c x^2 + d x + e = 0`, ascending, distinct (see
/// `solve_poly`).
pub fn solve_quartic(a: f64, b: f64, c: f64, d: f64, e: f64) -> Roots {
    solve_poly(&[e, d, c, b, a]).unwrap_or(Roots::EMPTY)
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

    // ----- Task 2: orientation predicate and Affine -----

    /// Exact power of two `2^k`, `k` in `-1022..=1023`.
    fn p2(k: i32) -> f64 {
        f64::from_bits(((k + 1023) as u64) << 52)
    }

    /// Uniform integer in `lo..=hi` from the seeded generator.
    fn ri(g: &mut Lcg, lo: i64, hi: i64) -> i64 {
        lo + ((g.next_u64() >> 20) % ((hi - lo + 1) as u64)) as i64
    }

    /// Exact orientation sign of integer points using 128-bit arithmetic.
    /// Coordinates must stay below 2^62 so differences fit in i64 and the
    /// products fit in i128.
    fn oracle_sign(a: (i64, i64), b: (i64, i64), c: (i64, i64)) -> i32 {
        let acx = (a.0 - c.0) as i128;
        let acy = (a.1 - c.1) as i128;
        let bcx = (b.0 - c.0) as i128;
        let bcy = (b.1 - c.1) as i128;
        let det = acx * bcy - acy * bcx;
        if det > 0 {
            1
        } else if det < 0 {
            -1
        } else {
            0
        }
    }

    fn sign_of(v: f64) -> i32 {
        if v > 0.0 {
            1
        } else if v < 0.0 {
            -1
        } else {
            0
        }
    }

    /// The plain (non-robust) orientation formula, for comparison only.
    fn naive_orient(a: Vec2, b: Vec2, c: Vec2) -> f64 {
        (a.x - c.x) * (b.y - c.y) - (a.y - c.y) * (b.x - c.x)
    }

    fn pt(p: (i64, i64), scale: f64) -> Vec2 {
        Vec2::new(p.0 as f64 * scale, p.1 as f64 * scale)
    }

    /// Integer triple that is exactly or almost collinear (c = a + k*(b-a) + tiny).
    fn near_collinear(g: &mut Lcg) -> ((i64, i64), (i64, i64), (i64, i64)) {
        let a = (ri(g, -(1 << 24), 1 << 24), ri(g, -(1 << 24), 1 << 24));
        let d = (ri(g, -(1 << 24), 1 << 24), ri(g, -(1 << 24), 1 << 24));
        let k = ri(g, -(1 << 16), 1 << 16);
        let e = (ri(g, -1, 1), ri(g, -1, 1));
        let b = (a.0 + d.0, a.1 + d.1);
        let c = (a.0 + d.0 * k + e.0, a.1 + d.1 * k + e.1);
        (a, b, c)
    }

    #[test]
    fn orient_basic_signs() {
        let o = Vec2::new(0.0, 0.0);
        let x = Vec2::new(1.0, 0.0);
        assert!(orient2d(o, x, Vec2::new(0.0, 1.0)) > 0.0);
        assert!(orient2d(o, x, Vec2::new(0.0, -1.0)) < 0.0);
        assert_eq!(orient2d(o, x, Vec2::new(2.0, 0.0)), 0.0);
        assert_eq!(orient2d(o, x, Vec2::new(-3.0, 0.0)), 0.0);
        assert_eq!(
            orientation(o, x, Vec2::new(0.0, 1.0)),
            Some(Orientation::CounterClockwise)
        );
        assert_eq!(orientation(o, x, Vec2::new(0.0, -1.0)), Some(Orientation::Clockwise));
        assert_eq!(orientation(o, x, Vec2::new(5.0, 0.0)), Some(Orientation::Collinear));
        // agrees with the sign convention of Vec2::cross on easy input
        let a = Vec2::new(1.0, 2.0);
        let b = Vec2::new(4.0, 3.0);
        let c = Vec2::new(2.0, 7.0);
        assert_eq!(sign_of(orient2d(a, b, c)), sign_of((a - c).cross(b - c)));
    }

    #[test]
    fn orient_enum_helpers() {
        assert_eq!(Orientation::Clockwise.sign(), -1);
        assert_eq!(Orientation::Collinear.sign(), 0);
        assert_eq!(Orientation::CounterClockwise.sign(), 1);
        assert_eq!(Orientation::Clockwise.reversed(), Orientation::CounterClockwise);
        assert_eq!(Orientation::CounterClockwise.reversed(), Orientation::Clockwise);
        assert_eq!(Orientation::Collinear.reversed(), Orientation::Collinear);
    }

    #[test]
    fn orient_degenerate_inputs() {
        let p = Vec2::new(3.0, 4.0);
        let q = Vec2::new(9.0, -2.0);
        assert_eq!(orient2d(p, p, p), 0.0);
        assert_eq!(orient2d(p, p, q), 0.0);
        assert_eq!(orient2d(p, q, p), 0.0);
        assert_eq!(orient2d(q, p, p), 0.0);
        assert_eq!(orient2d(Vec2::ZERO, Vec2::ZERO, Vec2::ZERO), 0.0);
        assert_eq!(orientation(p, p, q), Some(Orientation::Collinear));
    }

    #[test]
    fn orient_non_finite_input() {
        let o = Vec2::ZERO;
        let bad = [
            Vec2::new(f64::NAN, 0.0),
            Vec2::new(0.0, f64::NAN),
            Vec2::new(f64::INFINITY, 0.0),
            Vec2::new(0.0, f64::NEG_INFINITY),
        ];
        for &b in bad.iter() {
            assert!(orient2d(o, o, b).is_nan());
            assert!(orient2d(b, o, o).is_nan());
            assert!(orient2d(o, b, Vec2::new(1.0, 1.0)).is_nan());
            assert_eq!(orientation(o, o, b), None);
            assert_eq!(orientation(b, Vec2::new(1.0, 0.0), o), None);
        }
    }

    #[test]
    fn orient_matches_exact_oracle_near_collinear() {
        let mut g = Lcg(2024);
        let mut naive_wrong = 0;
        for _ in 0..3000 {
            let (a, b, c) = near_collinear(&mut g);
            let want = oracle_sign(a, b, c);
            // scale 2^-30 keeps values moderate; +-700 forces internal rescaling
            for &sh in [-30, 0, -700, 700].iter() {
                let s = p2(sh);
                let (pa, pb, pc) = (pt(a, s), pt(b, s), pt(c, s));
                assert_eq!(sign_of(orient2d(pa, pb, pc)), want);
                assert_eq!(
                    orientation(pa, pb, pc).map(|o| o.sign()),
                    Some(want),
                );
                if sh == -30 && sign_of(naive_orient(pa, pb, pc)) != want {
                    naive_wrong += 1;
                }
            }
        }
        // The test is only meaningful if the plain formula really fails here.
        assert!(naive_wrong > 0);
    }

    #[test]
    fn orient_scale_boundary_is_seamless() {
        // Coordinates up to about 2^41 * 2^sh straddle the 2^100 rescale threshold.
        let mut g = Lcg(77);
        for sh in 55..=75 {
            let s = p2(sh);
            for _ in 0..200 {
                let (a, b, c) = near_collinear(&mut g);
                assert_eq!(
                    sign_of(orient2d(pt(a, s), pt(b, s), pt(c, s))),
                    oracle_sign(a, b, c)
                );
            }
        }
    }

    #[test]
    fn orient_classic_ulp_grid() {
        // Points a = (0.5 + i*ulp, 0.5 + j*ulp), b = (12, 12), c = (24, 24).
        // In units of 2^-53 all coordinates are integers, so the oracle is exact.
        let u = p2(-53);
        let base: i64 = 1 << 52;
        let mut naive_wrong = 0;
        for i in 0..128i64 {
            for j in 0..128i64 {
                let a = Vec2::new(0.5 + (i as f64) * u, 0.5 + (j as f64) * u);
                let b = Vec2::new(12.0, 12.0);
                let c = Vec2::new(24.0, 24.0);
                let want = oracle_sign(
                    (base + i, base + j),
                    (12i64 << 53, 12i64 << 53),
                    (24i64 << 53, 24i64 << 53),
                );
                assert_eq!(sign_of(orient2d(a, b, c)), want);
                if sign_of(naive_orient(a, b, c)) != want {
                    naive_wrong += 1;
                }
            }
        }
        assert!(naive_wrong > 0);
    }

    #[test]
    fn orient_permutation_symmetry() {
        let mut g = Lcg(555);
        for _ in 0..2000 {
            let (a, b, c) = near_collinear(&mut g);
            let s = p2(-30);
            let (a, b, c) = (pt(a, s), pt(b, s), pt(c, s));
            let abc = orientation(a, b, c);
            assert!(abc.is_some());
            // cyclic permutations keep the orientation
            assert_eq!(abc, orientation(b, c, a));
            assert_eq!(abc, orientation(c, a, b));
            // odd permutations reverse it
            let rev = abc.map(|o| o.reversed());
            assert_eq!(rev, orientation(b, a, c));
            assert_eq!(rev, orientation(a, c, b));
            assert_eq!(rev, orientation(c, b, a));
        }
    }

    #[test]
    fn orient_extreme_magnitudes() {
        let z = Vec2::ZERO;
        // huge, exactly collinear along the diagonal
        assert_eq!(
            orient2d(z, Vec2::new(1e300, 1e300), Vec2::new(2e300, 2e300)),
            0.0
        );
        // one ulp above the diagonal: counter-clockwise, finite result
        let up = f64::from_bits(2e300f64.to_bits() + 1);
        let v = orient2d(z, Vec2::new(1e300, 1e300), Vec2::new(2e300, up));
        assert!(v > 0.0 && v.is_finite());
        let v = orient2d(z, Vec2::new(1e300, 1e300), Vec2::new(up, 2e300));
        assert!(v < 0.0 && v.is_finite());
        // tiny, exactly collinear, and one ulp off
        assert_eq!(
            orient2d(z, Vec2::new(1e-300, 1e-300), Vec2::new(2e-300, 2e-300)),
            0.0
        );
        let up = f64::from_bits(2e-300f64.to_bits() + 1);
        let v = orient2d(z, Vec2::new(1e-300, 1e-300), Vec2::new(2e-300, up));
        assert!(v > 0.0);
        // subnormals
        let s = f64::from_bits(1);
        assert!(orient2d(z, Vec2::new(s, 0.0), Vec2::new(0.0, s)) > 0.0);
        assert!(orient2d(z, Vec2::new(0.0, s), Vec2::new(s, 0.0)) < 0.0);
        // coordinates near f64::MAX: no overflow, correct sign
        let m = 1.7e308;
        let v = orient2d(Vec2::new(-m, -m), Vec2::new(m, -m), Vec2::new(0.0, m));
        assert!(v > 0.0 && v.is_finite());
        let v = orient2d(Vec2::new(-m, -m), Vec2::new(0.0, m), Vec2::new(m, -m));
        assert!(v < 0.0 && v.is_finite());
        // mixed magnitudes must not crash
        let _ = orient2d(z, Vec2::new(1e300, 1.0), Vec2::new(1.0, 1e-300));
    }

    #[test]
    fn orient_random_mixed_magnitudes_are_consistent() {
        // No oracle for arbitrary doubles here, so check exact antisymmetry and
        // that the sign agrees with the plain formula whenever that is clearly right.
        let mut g = Lcg(31337);
        for _ in 0..2000 {
            let mut v = [0.0f64; 6];
            for x in v.iter_mut() {
                let mag = p2(ri(&mut g, -40, 40) as i32);
                *x = g.range(-1.0, 1.0) * mag;
            }
            let a = Vec2::new(v[0], v[1]);
            let b = Vec2::new(v[2], v[3]);
            let c = Vec2::new(v[4], v[5]);
            let s = sign_of(orient2d(a, b, c));
            assert_eq!(s, -sign_of(orient2d(b, a, c)));
            assert_eq!(s, sign_of(orient2d(b, c, a)));
            let n = naive_orient(a, b, c);
            let scale = (a.x - c.x).abs() * (b.y - c.y).abs() + (a.y - c.y).abs() * (b.x - c.x).abs();
            if n.abs() > 1e-6 * scale {
                assert_eq!(s, sign_of(n));
            }
        }
    }

    #[test]
    fn diff_of_products_cases() {
        // a*d is not representable, so the plain formula rounds to 0
        let a = 134217729.0; // 2^27 + 1
        let d = 134217727.0; // 2^27 - 1
        let b = 134217728.0; // 2^27
        assert_eq!(a * d - b * b, 0.0);
        assert_eq!(diff_of_products(a, d, b, b), -1.0);
        assert_eq!(diff_of_products(2.0, 3.0, 1.0, 4.0), 2.0);
        assert_eq!(diff_of_products(0.0, 5.0, 0.0, 7.0), 0.0);
        // huge or non-finite input falls back to the plain formula
        assert!(diff_of_products(1e200, 1e200, 0.0, 0.0).is_infinite());
        assert!(diff_of_products(f64::NAN, 1.0, 0.0, 1.0).is_nan());
        assert!(diff_of_products(f64::INFINITY, 1.0, 0.0, 1.0).is_infinite());
    }

    #[test]
    fn diff_of_products_random_integers() {
        let mut g = Lcg(4242);
        for _ in 0..3000 {
            let x0 = ri(&mut g, -(1 << 40), 1 << 40);
            let x1 = ri(&mut g, -(1 << 40), 1 << 40);
            let x2 = ri(&mut g, -(1 << 40), 1 << 40);
            let x3 = ri(&mut g, -(1 << 40), 1 << 40);
            let exact = (x0 as i128) * (x1 as i128) - (x2 as i128) * (x3 as i128);
            let want = exact as f64; // nearest double to the exact integer
            let got = diff_of_products(x0 as f64, x1 as f64, x2 as f64, x3 as f64);
            if exact == 0 {
                assert_eq!(got, 0.0);
            } else {
                assert!((got - want).abs() <= 4.0 * 1.1102230246251565e-16 * want.abs());
            }
        }
    }

    #[test]
    fn affine_identity_and_arrays() {
        let p = Vec2::new(3.5, -2.0);
        assert_eq!(Affine::default(), Affine::IDENTITY);
        assert!(Affine::IDENTITY.is_identity());
        assert_eq!(Affine::IDENTITY.apply(p), p);
        assert_eq!(Affine::IDENTITY.apply_vector(p), p);
        assert_eq!(Affine::IDENTITY.determinant(), 1.0);
        assert!(!Affine::translation(Vec2::new(1.0, 0.0)).is_identity());
        let m = Affine::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
        assert_eq!(m.to_array(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(Affine::from_array(m.to_array()), m);
        assert_eq!(Affine::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), Some(m));
        assert_eq!(Affine::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]), None);
        assert_eq!(Affine::from_slice(&[0.0; 7]), None);
        assert_eq!(Affine::from_slice(&[]), None);
        assert_eq!(m.translation_part(), Vec2::new(5.0, 6.0));
        // matrix layout: x' = a*x + c*y + e, y' = b*x + d*y + f
        assert_eq!(m.apply(Vec2::new(1.0, 1.0)), Vec2::new(9.0, 12.0));
        assert_eq!(m.apply_vector(Vec2::new(1.0, 1.0)), Vec2::new(4.0, 6.0));
    }

    #[test]
    fn affine_basic_constructors() {
        let p = Vec2::new(1.0, 1.0);
        assert_eq!(Affine::translation(Vec2::new(2.0, -3.0)).apply(p), Vec2::new(3.0, -2.0));
        assert_eq!(Affine::scale(2.0, 3.0).apply(p), Vec2::new(2.0, 3.0));
        assert_eq!(Affine::scale(-1.0, 1.0).apply(Vec2::new(2.0, 5.0)), Vec2::new(-2.0, 5.0));
        let c = Vec2::new(3.0, 4.0);
        let s = Affine::scale_about(2.0, 3.0, c);
        assert_eq!(s.apply(c), c);
        assert_eq!(s.apply(Vec2::new(4.0, 5.0)), Vec2::new(5.0, 7.0));
        assert_eq!(Affine::shear(2.0, 0.0).apply(p), Vec2::new(3.0, 1.0));
        assert_eq!(Affine::shear(0.0, 3.0).apply(p), Vec2::new(1.0, 4.0));
    }

    #[test]
    fn affine_rotation_from_cos_sin() {
        let r = Affine::rotation_cos_sin(0.0, 1.0);
        assert!(r.is_some());
        let r = r.unwrap_or(Affine::IDENTITY);
        assert!(r.apply(Vec2::new(1.0, 0.0)).approx_eq(Vec2::new(0.0, 1.0), 1e-12));
        assert!(r.apply(Vec2::new(0.0, 1.0)).approx_eq(Vec2::new(-1.0, 0.0), 1e-12));
        // an unnormalized pair is normalized
        let r45 = Affine::rotation_cos_sin(3.0, 3.0).unwrap_or(Affine::IDENTITY);
        let h = 0.5f64.sqrt();
        assert!(r45.apply(Vec2::new(1.0, 0.0)).approx_eq(Vec2::new(h, h), 1e-12));
        assert!((r45.determinant() - 1.0).abs() < 1e-12);
        // rotation about a point keeps that point fixed and turns others around it
        let c = Vec2::new(1.0, 1.0);
        let ra = Affine::rotation_about_cos_sin(0.0, 1.0, c).unwrap_or(Affine::IDENTITY);
        assert!(ra.apply(c).approx_eq(c, 1e-12));
        assert!(ra.apply(Vec2::new(2.0, 1.0)).approx_eq(Vec2::new(1.0, 2.0), 1e-12));
        // invalid input
        assert_eq!(Affine::rotation_cos_sin(0.0, 0.0), None);
        assert_eq!(Affine::rotation_cos_sin(f64::NAN, 1.0), None);
        assert_eq!(Affine::rotation_cos_sin(f64::INFINITY, 0.0), None);
        assert_eq!(Affine::rotation_about_cos_sin(0.0, 0.0, c), None);
        // huge and tiny pairs are still normalized without overflow or underflow
        let big = Affine::rotation_cos_sin(1e300, 1e300).unwrap_or(Affine::IDENTITY);
        assert!(big.is_finite() && (big.a - h).abs() < 1e-12);
        let tiny = Affine::rotation_cos_sin(1e-320, 0.0).unwrap_or(Affine::scale(0.0, 0.0));
        assert!(tiny.approx_eq(&Affine::IDENTITY, 1e-12));
    }

    #[test]
    fn affine_composition_order() {
        let m = Affine::translation(Vec2::new(10.0, 0.0));
        let n = Affine::scale(2.0, 2.0);
        let p = Vec2::new(1.0, 1.0);
        // then: m first, then n  ->  (1+10, 1) * 2 = (22, 2)
        assert_eq!(m.then(&n).apply(p), Vec2::new(22.0, 2.0));
        // the other order: scale first, then translate -> (2+10, 2)
        assert_eq!(n.then(&m).apply(p), Vec2::new(12.0, 2.0));
        // operator form is the matrix product, right operand acts first
        assert_eq!((n * m).apply(p), Vec2::new(22.0, 2.0));
        assert_eq!((m * n).apply(p), Vec2::new(12.0, 2.0));
        assert_eq!(n * (m * p), (n * m) * p);
        assert_eq!(m.then(&Affine::IDENTITY), m);
        assert_eq!(Affine::IDENTITY.then(&m), m);
        // vectors ignore translation
        assert_eq!(m.apply_vector(p), p);
    }

    #[test]
    fn affine_determinant_and_sign() {
        assert_eq!(Affine::scale(2.0, 3.0).determinant(), 6.0);
        assert_eq!(Affine::scale(2.0, 3.0).determinant_sign(), Some(1));
        assert_eq!(Affine::scale(-1.0, 1.0).determinant_sign(), Some(-1));
        assert!(Affine::scale(-1.0, 1.0).is_orientation_reversing());
        assert!(!Affine::scale(1.0, 1.0).is_orientation_reversing());
        // exactly singular
        let sing = Affine::new(1.0, 2.0, 2.0, 4.0, 7.0, 8.0);
        assert_eq!(sing.determinant_sign(), Some(0));
        assert_eq!(sing.determinant(), 0.0);
        assert_eq!(Affine::new(0.0, 0.0, 0.0, 0.0, 1.0, 1.0).determinant_sign(), Some(0));
        // determinant whose plain formula rounds to 0 but is exactly -1
        let tricky = Affine::new(134217729.0, 134217728.0, 134217728.0, 134217727.0, 0.0, 0.0);
        assert_eq!(tricky.determinant(), -1.0);
        assert_eq!(tricky.determinant_sign(), Some(-1));
        assert!(tricky.is_orientation_reversing());
        // non-finite coefficients
        let nan = Affine::new(f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0);
        assert_eq!(nan.determinant_sign(), None);
        assert!(!nan.is_orientation_reversing());
        assert!(!nan.is_finite());
        let inf = Affine::new(1.0, 0.0, 0.0, 1.0, f64::INFINITY, 0.0);
        assert_eq!(inf.determinant_sign(), None);
    }

    #[test]
    fn affine_inverse_cases() {
        let m = Affine::new(2.0, 0.0, 0.0, 4.0, 6.0, 8.0);
        let inv = m.inverse().unwrap_or(Affine::IDENTITY);
        assert_eq!(inv, Affine::new(0.5, 0.0, 0.0, 0.25, -3.0, -2.0));
        assert!(m.is_invertible());
        // singular, non-finite and overflowing matrices have no inverse
        assert_eq!(Affine::new(1.0, 2.0, 2.0, 4.0, 0.0, 0.0).inverse(), None);
        assert_eq!(Affine::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0).inverse(), None);
        assert_eq!(Affine::new(f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0).inverse(), None);
        assert!(!Affine::scale(1e200, 1e200).is_invertible());
        let _ = Affine::scale(1e-200, 1e-200).inverse(); // must not panic
        // the plain determinant of this matrix rounds to 0 but it is invertible
        let tricky = Affine::new(134217729.0, 134217728.0, 134217728.0, 134217727.0, 0.0, 0.0);
        let ti = tricky.inverse().unwrap_or(Affine::IDENTITY);
        assert_eq!(ti.a, -134217727.0);
        assert_eq!(ti.b, 134217728.0);
        assert_eq!(ti.c, 134217728.0);
        assert_eq!(ti.d, -134217729.0);
        // near-singular but invertible: det is exactly 2^-52
        let eps = p2(-52);
        let ns = Affine::new(1.0, 1.0, 1.0, 1.0 + eps, 0.0, 0.0);
        let nsi = ns.inverse().unwrap_or(Affine::IDENTITY);
        assert_eq!(nsi.a, 4503599627370497.0); // 2^52 + 1
        assert_eq!(nsi.b, -4503599627370496.0);
        assert_eq!(nsi.c, -4503599627370496.0);
        assert_eq!(nsi.d, 4503599627370496.0);
    }

    #[test]
    fn affine_transform_rect() {
        let r = Rect::new(0.0, 0.0, 2.0, 1.0);
        let rot = Affine::rotation_cos_sin(0.0, 1.0).unwrap_or(Affine::IDENTITY);
        let t = rot.transform_rect(&r);
        assert!(t.min.approx_eq(Vec2::new(-1.0, 0.0), 1e-12));
        assert!(t.max.approx_eq(Vec2::new(0.0, 2.0), 1e-12));
        // mirroring keeps min <= max
        let m = Affine::scale(-2.0, 1.0).transform_rect(&Rect::new(1.0, 1.0, 3.0, 2.0));
        assert_eq!(m, Rect::new(-6.0, 1.0, -2.0, 2.0));
        assert_eq!(
            Affine::translation(Vec2::new(5.0, -1.0)).transform_rect(&r),
            Rect::new(5.0, -1.0, 7.0, 0.0)
        );
        // empty and invalid cases give EMPTY
        assert!(Affine::IDENTITY.transform_rect(&Rect::EMPTY).is_empty());
        assert!(Affine::new(f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0).transform_rect(&r).is_empty());
        let inf = Rect::new(f64::NEG_INFINITY, 0.0, f64::INFINITY, 1.0);
        assert!(Affine::IDENTITY.transform_rect(&inf).is_empty());
        // a degenerate transform collapses the rect to a segment, not to EMPTY
        let flat = Affine::scale(0.0, 1.0).transform_rect(&r);
        assert_eq!(flat, Rect::new(0.0, 0.0, 0.0, 1.0));
    }

    #[test]
    fn affine_approx_eq_and_mul_vec() {
        let a = Affine::new(1.0, 0.0, 0.0, 1.0, 5.0, 5.0);
        let b = Affine::new(1.0 + 1e-10, 0.0, 0.0, 1.0, 5.0, 5.0 - 1e-10);
        assert!(a.approx_eq(&b, EPS_DIST));
        assert!(!a.approx_eq(&Affine::IDENTITY, EPS_DIST));
        assert_eq!(a * Vec2::new(1.0, 2.0), Vec2::new(6.0, 7.0));
    }

    #[test]
    fn affine_random_inverse_and_composition() {
        let mut g = Lcg(808);
        let mut checked = 0;
        for _ in 0..1000 {
            let m = Affine::new(
                g.range(-10.0, 10.0),
                g.range(-10.0, 10.0),
                g.range(-10.0, 10.0),
                g.range(-10.0, 10.0),
                g.range(-100.0, 100.0),
                g.range(-100.0, 100.0),
            );
            let n = Affine::new(
                g.range(-3.0, 3.0),
                g.range(-3.0, 3.0),
                g.range(-3.0, 3.0),
                g.range(-3.0, 3.0),
                g.range(-50.0, 50.0),
                g.range(-50.0, 50.0),
            );
            let p = Vec2::new(g.range(-100.0, 100.0), g.range(-100.0, 100.0));
            // composition agrees with applying one after the other
            let seq = n.apply(m.apply(p));
            assert!(m.then(&n).apply(p).approx_eq(seq, 1e-9));
            assert!((n * m).apply(p).approx_eq(seq, 1e-9));
            // inverse round trip for well-conditioned matrices
            if m.determinant().abs() < 0.5 {
                continue;
            }
            let inv = match m.inverse() {
                Some(i) => i,
                None => {
                    assert!(false, "well-conditioned matrix must be invertible");
                    continue;
                }
            };
            assert!(inv.apply(m.apply(p)).approx_eq(p, 1e-9));
            assert!(m.apply(inv.apply(p)).approx_eq(p, 1e-9));
            assert!(m.then(&inv).approx_eq(&Affine::IDENTITY, 1e-9));
            checked += 1;
        }
        assert!(checked > 100);
    }

    #[test]
    fn affine_associativity() {
        let mut g = Lcg(99);
        for _ in 0..300 {
            let mk = |g: &mut Lcg| {
                Affine::new(
                    g.range(-2.0, 2.0),
                    g.range(-2.0, 2.0),
                    g.range(-2.0, 2.0),
                    g.range(-2.0, 2.0),
                    g.range(-20.0, 20.0),
                    g.range(-20.0, 20.0),
                )
            };
            let a = mk(&mut g);
            let b = mk(&mut g);
            let c = mk(&mut g);
            assert!(((a * b) * c).approx_eq(&(a * (b * c)), 1e-9));
        }
    }

    #[test]
    fn affine_preserves_or_flips_orientation() {
        // Small integers keep every operation exact, so the sign relation is exact:
        // orient(M a, M b, M c) = sign(det M) * orient(a, b, c).
        let mut g = Lcg(2718);
        let mut nonzero = 0;
        for _ in 0..3000 {
            let m = Affine::new(
                ri(&mut g, -5, 5) as f64,
                ri(&mut g, -5, 5) as f64,
                ri(&mut g, -5, 5) as f64,
                ri(&mut g, -5, 5) as f64,
                ri(&mut g, -20, 20) as f64,
                ri(&mut g, -20, 20) as f64,
            );
            let mut pts = [Vec2::ZERO; 3];
            for p in pts.iter_mut() {
                *p = Vec2::new(ri(&mut g, -50, 50) as f64, ri(&mut g, -50, 50) as f64);
            }
            let before = sign_of(orient2d(pts[0], pts[1], pts[2]));
            let after = sign_of(orient2d(m.apply(pts[0]), m.apply(pts[1]), m.apply(pts[2])));
            let det = match m.determinant_sign() {
                Some(s) => s,
                None => {
                    assert!(false, "finite matrix must have a determinant sign");
                    0
                }
            };
            assert_eq!(after, det * before);
            if after != 0 {
                nonzero += 1;
            }
        }
        assert!(nonzero > 100);
    }

    // ----- Task 3: deterministic elementary functions and polynomial roots -----

    fn rel_err(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs().max(1e-300)
    }

    /// Product of `(x - r_i)` as ascending-power coefficients.
    fn poly_from_roots(roots: &[f64]) -> Vec<f64> {
        let mut c = vec![1.0f64];
        for &r in roots {
            let mut nc = vec![0.0f64; c.len() + 1];
            for (i, &a) in c.iter().enumerate() {
                nc[i + 1] += a;
                nc[i] -= r * a;
            }
            c = nc;
        }
        c
    }

    fn assert_roots(got: &Roots, want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len(), "got {:?}, want {:?}", got.as_slice(), want);
        for (g, w) in got.as_slice().iter().zip(want.iter()) {
            assert!((g - w).abs() <= tol * (1.0 + w.abs()), "got {:?}, want {:?}", got.as_slice(), want);
        }
    }

    #[test]
    fn trig_special_and_exact_values() {
        assert_eq!(sin(0.0), 0.0);
        assert!(sin(-0.0).is_sign_negative());
        assert_eq!(cos(0.0), 1.0);
        assert_eq!(cos(-0.0), 1.0);
        assert_eq!(sin_cos(0.0), (0.0, 1.0));
        assert!((sin(FRAC_PI_2) - 1.0).abs() < 1e-16);
        assert!(cos(FRAC_PI_2).abs() < 1e-16);
        assert!(sin(PI).abs() < 2e-16);
        assert!((cos(PI) + 1.0).abs() < 1e-16);
        assert!(sin(TAU).abs() < 3e-16);
        assert!((cos(TAU) - 1.0).abs() < 1e-16);
        assert!((sin(PI / 6.0) - 0.5).abs() < 1e-15);
        assert!((cos(PI / 3.0) - 0.5).abs() < 1e-15);
        assert!((sin(PI / 4.0) - 0.5f64.sqrt()).abs() < 1e-15);
        // tiny angles are returned as is
        assert_eq!(sin(1e-30), 1e-30);
        assert_eq!(cos(1e-30), 1.0);
        assert_eq!(sin(5e-324), 5e-324);
    }

    #[test]
    fn trig_invalid_input_gives_nan() {
        for &x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 2e8, -2e8, 1e300].iter() {
            assert!(sin(x).is_nan());
            assert!(cos(x).is_nan());
            let (s, c) = sin_cos(x);
            assert!(s.is_nan() && c.is_nan());
        }
        assert!(sin(TRIG_MAX_ARG).is_finite());
        assert!(cos(-TRIG_MAX_ARG).is_finite());
    }

    #[test]
    fn trig_matches_std_within_tolerance() {
        let mut g = Lcg(4711);
        for _ in 0..4000 {
            let mag = 10f64.powi(ri(&mut g, -3, 8) as i32);
            let x = g.range(-1.0, 1.0) * mag;
            assert!((sin(x) - x.sin()).abs() < 1e-15, "sin({})", x);
            assert!((cos(x) - x.cos()).abs() < 1e-15, "cos({})", x);
            assert_eq!(sin_cos(x), (sin(x), cos(x)));
        }
    }

    #[test]
    fn trig_identities() {
        let mut g = Lcg(99);
        for _ in 0..2000 {
            let x = g.range(-1000.0, 1000.0);
            let y = g.range(-10.0, 10.0);
            let (s, c) = sin_cos(x);
            assert!((s * s + c * c - 1.0).abs() < 1e-15);
            assert!((sin(-x) + s).abs() < 1e-15);
            assert!((cos(-x) - c).abs() < 1e-15);
            // angle addition
            let lhs = sin(x + y);
            let rhs = s * cos(y) + c * sin(y);
            assert!((lhs - rhs).abs() < 3e-13);
            // periodicity (TAU is rounded, hence the looser bound)
            assert!((sin(x + TAU) - s).abs() < 1e-12);
        }
    }

    #[test]
    fn atan_cases() {
        assert_eq!(atan(0.0), 0.0);
        assert!(atan(-0.0).is_sign_negative());
        assert!(atan(f64::NAN).is_nan());
        assert_eq!(atan(f64::INFINITY), FRAC_PI_2);
        assert_eq!(atan(f64::NEG_INFINITY), -FRAC_PI_2);
        assert!((atan(1.0) - PI / 4.0).abs() < 1e-15);
        assert!((atan(-1.0) + PI / 4.0).abs() < 1e-15);
        let mut g = Lcg(31);
        for _ in 0..3000 {
            let x = g.range(-1.0, 1.0) * 10f64.powi(ri(&mut g, -12, 12) as i32);
            assert!((atan(x) - x.atan()).abs() < 1e-15, "atan({})", x);
            assert_eq!(atan(-x), -atan(x));
        }
    }

    #[test]
    fn atan2_quadrants_and_special_cases() {
        assert_eq!(atan2(0.0, 1.0), 0.0);
        assert!(atan2(-0.0, 1.0).is_sign_negative());
        assert_eq!(atan2(0.0, -1.0), PI);
        assert_eq!(atan2(-0.0, -1.0), -PI);
        assert_eq!(atan2(0.0, 0.0), 0.0);
        assert_eq!(atan2(0.0, -0.0), PI);
        assert_eq!(atan2(-0.0, -0.0), -PI);
        assert_eq!(atan2(1.0, 0.0), FRAC_PI_2);
        assert_eq!(atan2(-1.0, 0.0), -FRAC_PI_2);
        assert_eq!(atan2(1.0, -0.0), FRAC_PI_2);
        assert_eq!(atan2(f64::INFINITY, 1.0), FRAC_PI_2);
        assert_eq!(atan2(f64::NEG_INFINITY, 1.0), -FRAC_PI_2);
        assert_eq!(atan2(1.0, f64::INFINITY), 0.0);
        assert!(atan2(-1.0, f64::INFINITY).is_sign_negative());
        assert_eq!(atan2(1.0, f64::NEG_INFINITY), PI);
        assert_eq!(atan2(f64::INFINITY, f64::INFINITY), 0.25 * PI);
        assert_eq!(atan2(f64::INFINITY, f64::NEG_INFINITY), 0.75 * PI);
        assert_eq!(atan2(f64::NEG_INFINITY, f64::INFINITY), -0.25 * PI);
        assert!(atan2(f64::NAN, 1.0).is_nan());
        assert!(atan2(1.0, f64::NAN).is_nan());
        assert!((atan2(1.0, 1.0) - PI / 4.0).abs() < 1e-15);
        assert!((atan2(1.0, -1.0) - 3.0 * PI / 4.0).abs() < 1e-15);
        assert!((atan2(-1.0, -1.0) + 3.0 * PI / 4.0).abs() < 1e-15);
        assert!((atan2(-1.0, 1.0) + PI / 4.0).abs() < 1e-15);
        // ratio under/overflow must not crash or leave the range
        assert_eq!(atan2(1e-300, 1e300), 0.0);
        assert!((atan2(1e300, 1e-300) - FRAC_PI_2).abs() < 1e-15);
        assert!(atan2(5e-324, 1.0).abs() <= 5e-324);
    }

    #[test]
    fn atan2_matches_std_and_round_trips_angles() {
        let mut g = Lcg(2025);
        for _ in 0..4000 {
            let x = g.range(-1.0, 1.0) * 10f64.powi(ri(&mut g, -12, 12) as i32);
            let y = g.range(-1.0, 1.0) * 10f64.powi(ri(&mut g, -12, 12) as i32);
            let r = atan2(y, x);
            assert!(r.abs() <= PI + 1e-15);
            assert!((r - y.atan2(x)).abs() < 1e-15, "atan2({}, {})", y, x);
        }
        for i in -30..=30 {
            let a = (i as f64) * 0.1;
            let (s, c) = sin_cos(a);
            assert!((atan2(s, c) - a).abs() < 1e-15);
        }
    }

    #[test]
    fn exp_ln_special_values() {
        assert_eq!(exp(0.0), 1.0);
        assert!(exp(f64::NAN).is_nan());
        assert_eq!(exp(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp(710.0), f64::INFINITY);
        assert_eq!(exp(-746.0), 0.0);
        assert!(exp(-745.0) > 0.0 && exp(-745.0) < 1e-323); // subnormal
        assert!(exp(709.0).is_finite());
        assert_eq!(ln(1.0), 0.0);
        assert_eq!(ln(0.0), f64::NEG_INFINITY);
        assert_eq!(ln(-0.0), f64::NEG_INFINITY);
        assert!(ln(-1.0).is_nan());
        assert!(ln(f64::NAN).is_nan());
        assert_eq!(ln(f64::INFINITY), f64::INFINITY);
        assert!((ln(2.0) - core::f64::consts::LN_2).abs() < 1e-16);
        assert!((ln(5e-324) + 744.4400719213812).abs() < 1e-10); // subnormal input
    }

    #[test]
    fn exp_ln_match_std_and_invert_each_other() {
        let mut g = Lcg(808);
        for _ in 0..4000 {
            let x = g.range(-700.0, 700.0);
            assert!(rel_err(exp(x), x.exp()) < 1e-15, "exp({})", x);
            let y = 10f64.powf(g.range(-300.0, 300.0));
            assert!(rel_err(ln(y), y.ln()) < 2e-15, "ln({})", y);
            let z = 1.0 + g.range(-1.0, 1.0) * 1e-3; // accuracy right next to 1
            assert!(rel_err(ln(z), z.ln()) < 2e-15, "ln({})", z);
            let w = 10f64.powf(g.range(-10.0, 10.0));
            assert!(rel_err(exp(ln(w)), w) < 1e-14);
        }
    }

    #[test]
    fn pow_special_cases() {
        assert_eq!(pow(f64::NAN, 0.0), 1.0);
        assert_eq!(pow(1.0, f64::NAN), 1.0);
        assert!(pow(f64::NAN, 1.0).is_nan());
        assert!(pow(2.0, f64::NAN).is_nan());
        assert_eq!(pow(-2.0, 3.0), -8.0);
        assert_eq!(pow(-2.0, 2.0), 4.0);
        assert_eq!(pow(-2.0, -3.0), -0.125);
        assert!(pow(-2.0, 0.5).is_nan());
        assert_eq!(pow(0.0, -1.0), f64::INFINITY);
        assert_eq!(pow(-0.0, -3.0), f64::NEG_INFINITY);
        assert_eq!(pow(-0.0, -2.0), f64::INFINITY);
        assert_eq!(pow(0.0, 2.5), 0.0);
        assert!(pow(-0.0, 3.0).is_sign_negative());
        assert_eq!(pow(f64::INFINITY, -1.0), 0.0);
        assert_eq!(pow(f64::INFINITY, 2.0), f64::INFINITY);
        assert_eq!(pow(f64::NEG_INFINITY, 3.0), f64::NEG_INFINITY);
        assert_eq!(pow(f64::NEG_INFINITY, 2.0), f64::INFINITY);
        assert!(pow(f64::NEG_INFINITY, -3.0).is_sign_negative());
        assert_eq!(pow(2.0, f64::INFINITY), f64::INFINITY);
        assert_eq!(pow(0.5, f64::INFINITY), 0.0);
        assert_eq!(pow(2.0, f64::NEG_INFINITY), 0.0);
        assert_eq!(pow(-1.0, f64::INFINITY), 1.0);
    }

    #[test]
    fn pow_values_and_accuracy() {
        assert_eq!(pow(2.0, 10.0), 1024.0);
        assert_eq!(pow(2.0, -2.0), 0.25);
        assert_eq!(pow(5.0, 0.0), 1.0);
        assert_eq!(pow(7.0, 1.0), 7.0);
        assert!(rel_err(pow(2.0, 0.5), core::f64::consts::SQRT_2) < 1e-15);
        assert!(rel_err(pow(10.0, -2.0), 0.01) < 1e-15);
        assert!(rel_err(pow(2.0, 1023.0), 8.98846567431158e307) < 1e-12);
        assert!(pow(2.0, -1074.0) > 0.0 && pow(2.0, -1074.0) < 1e-323);
        assert_eq!(pow(10.0, 400.0), f64::INFINITY);
        assert_eq!(pow(10.0, -400.0), 0.0);
        assert!(rel_err(pow(-3.0, 17.0), -129140163.0) < 1e-12);
        assert!(rel_err(pow(-3.0, 18.0), 387420489.0) < 1e-12);
        // huge integer exponents are even integers: a negative base stays real
        assert_eq!(pow(-1.0, 1e300), 1.0);
        let mut g = Lcg(606);
        for _ in 0..3000 {
            let x = 10f64.powf(g.range(-3.0, 3.0));
            let y = g.range(-10.0, 10.0);
            assert!(rel_err(pow(x, y), x.powf(y)) < 1e-13, "pow({}, {})", x, y);
            let n = ri(&mut g, -16, 16) as f64;
            assert!(rel_err(pow(x, n), x.powf(n)) < 1e-14, "pow({}, {})", x, n);
            let s = -x;
            assert_eq!(pow(s, 3.0), -pow(x, 3.0));
        }
    }

    #[test]
    fn elementary_functions_are_bit_exact_goldens() {
        // Golden bit patterns from a Python port that performs the same IEEE
        // operations in the same order; any platform must reproduce them exactly.
        assert_eq!(sin(1.0f64).to_bits(), 0x3feaed548f090cee);
        assert_eq!(cos(1.0f64).to_bits(), 0x3fe14a280fb5068c);
        assert_eq!(sin(2.5f64).to_bits(), 0x3fe326af0dcfcab0);
        assert_eq!(cos(2.5f64).to_bits(), 0xbfe9a2f7ef858b7d);
        assert_eq!(sin(-3.0f64).to_bits(), 0xbfc210386db6d55b);
        assert_eq!(cos(-3.0f64).to_bits(), 0xbfefae04be85e5d2);
        assert_eq!(sin(100.0f64).to_bits(), 0xbfe03425b78c4db8);
        assert_eq!(cos(100.0f64).to_bits(), 0x3feb981dbf665fe0);
        assert_eq!(sin(12345.678f64).to_bits(), 0xbfe687d5890974a5);
        assert_eq!(cos(12345.678f64).to_bits(), 0x3fe6b94c3bbe24b8);
        assert_eq!(sin(1000000.0f64).to_bits(), 0xbfd6664b2568d868);
        assert_eq!(cos(1000000.0f64).to_bits(), 0x3fedf9df9906d32c);
        assert_eq!(atan2(1.0f64, 2.0f64).to_bits(), 0x3fddac670561bb4f);
        assert_eq!(atan2(-3.0f64, -4.0f64).to_bits(), 0xc003fc176b7a8560);
        assert_eq!(atan2(0.5f64, -0.25f64).to_bits(), 0x4000468a8ace4df6);
        assert_eq!(exp(0.5f64).to_bits(), 0x3ffa61298e1e069c);
        assert_eq!(exp(1.0f64).to_bits(), 0x4005bf0a8b14576a);
        assert_eq!(exp(10.0f64).to_bits(), 0x40d5829dcf950560);
        assert_eq!(exp(-3.7f64).to_bits(), 0x3f99511fc6871044);
        assert_eq!(ln(0.5f64).to_bits(), 0xbfe62e42fefa39ef);
        assert_eq!(ln(2.0f64).to_bits(), 0x3fe62e42fefa39ef);
        assert_eq!(ln(10.0f64).to_bits(), 0x40026bb1bbb55516);
        assert_eq!(ln(1e-05f64).to_bits(), 0xc027069e2aa2aa5b);
        assert_eq!(pow(2.0f64, 0.5f64).to_bits(), 0x3ff6a09e667f3bcc);
        assert_eq!(pow(10.0f64, 2.5f64).to_bits(), 0x4073c3a4edfa975e);
        assert_eq!(pow(3.0f64, -4.5f64).to_bits(), 0x3f7d32052b8e89a7);
    }

    #[test]
    fn affine_rotation_from_angle() {
        assert_eq!(Affine::rotation(0.0), Some(Affine::IDENTITY));
        let r = Affine::rotation(FRAC_PI_2).unwrap_or(Affine::scale(0.0, 0.0));
        assert!(r.apply(Vec2::new(1.0, 0.0)).approx_eq(Vec2::new(0.0, 1.0), 1e-15));
        let r = Affine::rotation(PI).unwrap_or(Affine::scale(0.0, 0.0));
        assert!(r.apply(Vec2::new(1.0, 0.0)).approx_eq(Vec2::new(-1.0, 0.0), 1e-15));
        assert_eq!(Affine::rotation(f64::NAN), None);
        assert_eq!(Affine::rotation(f64::INFINITY), None);
        assert_eq!(Affine::rotation(1e9), None);
        assert_eq!(Affine::rotation_about(f64::NAN, Vec2::ZERO), None);
        let c = Vec2::new(5.0, -2.0);
        let ra = Affine::rotation_about(0.7, c).unwrap_or(Affine::scale(0.0, 0.0));
        assert!(ra.apply(c).approx_eq(c, 1e-12));
        assert!(ra.determinant_sign() == Some(1));
        for i in -30..=30 {
            let a = (i as f64) * 0.1;
            let rot = Affine::rotation(a).unwrap_or(Affine::scale(0.0, 0.0));
            let v = rot.apply(Vec2::new(1.0, 0.0));
            assert!((atan2(v.y, v.x) - a).abs() < 1e-15);
            assert!((v.length() - 1.0).abs() < 1e-15);
        }
    }

    #[test]
    fn quadratic_cases() {
        assert_roots(&solve_quadratic(1.0, -3.0, 2.0), &[1.0, 2.0], 1e-15);
        assert_roots(&solve_quadratic(1.0, 0.0, -1.0), &[-1.0, 1.0], 1e-15);
        assert_roots(&solve_quadratic(-2.0, 0.0, 8.0), &[-2.0, 2.0], 1e-15);
        assert_roots(&solve_quadratic(2.0, -4.0, 0.0), &[0.0, 2.0], 1e-15);
        assert_roots(&solve_quadratic(1.0, -2.0, 1.0), &[1.0], 1e-15); // exact double root
        assert_roots(&solve_quadratic(1.0, 0.0, 0.0), &[0.0], 1e-15);
        assert!(solve_quadratic(1.0, 0.0, 1.0).is_empty());
        // degenerate: linear, constant, zero, non-finite
        assert_roots(&solve_quadratic(0.0, 2.0, -4.0), &[2.0], 1e-15);
        assert!(solve_quadratic(0.0, 0.0, 5.0).is_empty());
        assert!(solve_quadratic(0.0, 0.0, 0.0).is_empty());
        assert!(solve_quadratic(f64::NAN, 1.0, 1.0).is_empty());
        assert!(solve_quadratic(1.0, f64::INFINITY, 1.0).is_empty());
        // huge and tiny scales
        assert_roots(&solve_quadratic(1e200, -3e200, 2e200), &[1.0, 2.0], 1e-14);
        assert_roots(&solve_quadratic(1e-200, -3e-200, 2e-200), &[1.0, 2.0], 1e-14);
        assert_roots(&solve_quadratic(1e-300, 0.0, -1.0), &[-1e150, 1e150], 1e-14);
        // cancellation-free: roots 1e-8 and 1e8
        let r = solve_quadratic(1.0, -1e8, 1.0);
        assert_eq!(r.len(), 2);
        assert!(rel_err(r.as_slice()[0], 1e-8) < 1e-14);
        assert!(rel_err(r.as_slice()[1], 1e8) < 1e-14);
        // b*b underflows: still the correct pair
        let r = solve_quadratic(1e300, 1.0, 1e-320);
        assert!(r.len() == 2 && rel_err(r.as_slice()[0], -1e-300) < 1e-12);
        // a root that overflows f64 is dropped, not returned as infinity
        let r = solve_quadratic(5e-324, 1.0, 1e-300);
        assert!(r.as_slice().iter().all(|v| v.is_finite()));
        // a double root built from rounded coefficients is still found once
        let c = poly_from_roots(&[0.1, 0.1]);
        assert_eq!(solve_quadratic(c[2], c[1], c[0]).len(), 1);
    }

    #[test]
    fn cubic_and_quartic_cases() {
        assert_roots(&solve_cubic(1.0, -6.0, 11.0, -6.0), &[1.0, 2.0, 3.0], 1e-14);
        assert_roots(&solve_cubic(-1.0, 6.0, -11.0, 6.0), &[1.0, 2.0, 3.0], 1e-14);
        assert_roots(&solve_cubic(1e100, -6e100, 11e100, -6e100), &[1.0, 2.0, 3.0], 1e-14);
        assert_roots(&solve_cubic(1.0, 0.0, 0.0, 1.0), &[-1.0], 1e-15);
        assert_roots(&solve_cubic(1.0, 0.0, 0.0, 0.0), &[0.0], 1e-15);
        assert_roots(&solve_cubic(1.0, 0.0, 1.0, 0.0), &[0.0], 1e-15);
        assert_roots(&solve_cubic(1.0, -3.0, 3.0, -1.0), &[1.0], 1e-5); // triple root
        assert_roots(&solve_cubic(0.0, 1.0, -3.0, 2.0), &[1.0, 2.0], 1e-14); // degree drops
        let r = solve_cubic(1.0, 0.0, 0.0, -1e-300);
        assert!(r.len() == 1 && rel_err(r.as_slice()[0], 1e-100) < 1e-12);
        let r = solve_cubic(1.0, 0.0, 0.0, -1e300);
        assert!(r.len() == 1 && rel_err(r.as_slice()[0], 1e100) < 1e-12);
        assert!(solve_cubic(f64::NAN, 1.0, 1.0, 1.0).is_empty());
        // (x+2)(x+1)(x-1)(x-3) = x^4 - x^3 - 7x^2 + x + 6
        assert_roots(&solve_quartic(1.0, -1.0, -7.0, 1.0, 6.0), &[-2.0, -1.0, 1.0, 3.0], 1e-13);
        assert_roots(&solve_quartic(1.0, 0.0, -5.0, 0.0, 4.0), &[-2.0, -1.0, 1.0, 2.0], 1e-14);
        assert_roots(&solve_quartic(1.0, 0.0, -2.0, 0.0, 1.0), &[-1.0, 1.0], 1e-7); // double roots
        assert!(solve_quartic(1.0, 0.0, 0.0, 0.0, 1.0).is_empty());
        assert_roots(&solve_quartic(1.0, 0.0, 0.0, 0.0, 0.0), &[0.0], 1e-15);
        assert_roots(&solve_quartic(0.0, 0.0, 1.0, 0.0, -1.0), &[-1.0, 1.0], 1e-15);
    }

    #[test]
    fn solve_poly_limits_and_intervals() {
        // invalid / degenerate input
        assert!(solve_poly(&[1.0, f64::NAN, 1.0]).is_none());
        assert!(solve_poly(&[1.0, f64::INFINITY]).is_none());
        assert!(solve_poly(&[0.0; 10]).map(|r| r.is_empty()) == Some(true)); // zero polynomial
        assert!(solve_poly(&[]).map(|r| r.is_empty()) == Some(true));
        assert!(solve_poly(&[3.0]).map(|r| r.is_empty()) == Some(true));
        assert!(solve_poly(&[1.0; 10]).is_none()); // degree 9
        assert!(solve_poly(&[1.0; 9]).is_some()); // degree 8
        // exactly-zero leading coefficients are dropped
        let mut c = vec![-1.0, 0.0, 1.0];
        c.extend_from_slice(&[0.0; 12]);
        assert_roots(&solve_poly(&c).unwrap_or(Roots::EMPTY), &[-1.0, 1.0], 1e-15);
        // intervals
        let p = [-6.0, 11.0, -6.0, 1.0];
        assert_roots(&solve_poly_in(&p, 1.5, 2.5).unwrap_or(Roots::EMPTY), &[2.0], 1e-15);
        assert_roots(&solve_poly_in(&p, 3.0, 3.0).unwrap_or(Roots::EMPTY), &[3.0], 1e-15);
        assert_roots(&solve_poly_in(&p, 0.0, f64::INFINITY).unwrap_or(Roots::EMPTY), &[1.0, 2.0, 3.0], 1e-14);
        assert_roots(&solve_poly_in(&p, f64::NEG_INFINITY, 1.0).unwrap_or(Roots::EMPTY), &[1.0], 1e-14);
        assert!(solve_poly_in(&p, 4.0, 5.0).map(|r| r.is_empty()) == Some(true));
        assert!(solve_poly_in(&p, 5.0, 4.0).map(|r| r.is_empty()) == Some(true));
        assert!(solve_poly_in(&p, f64::NAN, 4.0).is_none());
        // Wilkinson-style: roots 1..8 (ill-conditioned, so a loose tolerance)
        let w: Vec<f64> = (1..=8).map(|i| i as f64).collect();
        let c = poly_from_roots(&w);
        let r = solve_poly(&c).unwrap_or(Roots::EMPTY);
        assert_roots(&r, &w, 1e-8);
    }

    #[test]
    fn solve_poly_random_known_roots() {
        let mut g = Lcg(1234);
        for _ in 0..600 {
            let deg = ri(&mut g, 1, 6) as usize;
            // well separated roots in about [-5, 5]
            let step = 10.0 / (deg as f64);
            let roots: Vec<f64> =
                (0..deg).map(|i| -5.0 + step * (i as f64 + 0.5) + g.range(-0.3, 0.3)).collect();
            let c = poly_from_roots(&roots);
            let got = solve_poly(&c).unwrap_or(Roots::EMPTY);
            assert_roots(&got, &roots, 1e-8);
            assert!(got.as_slice().windows(2).all(|p| p[0] < p[1]));
            // negated polynomial has the same roots
            let neg: Vec<f64> = c.iter().map(|v| -v).collect();
            assert_roots(&solve_poly(&neg).unwrap_or(Roots::EMPTY), &roots, 1e-8);
        }
        // repeated roots: every true root is found and nothing else is invented
        for _ in 0..300 {
            let r0 = g.range(-4.0, 4.0);
            let r1 = r0 + g.range(1.0, 3.0);
            let c = poly_from_roots(&[r0, r0, r1]);
            let got = solve_poly(&c).unwrap_or(Roots::EMPTY);
            for &w in [r0, r1].iter() {
                assert!(got.as_slice().iter().any(|v| (v - w).abs() < 1e-6 * (1.0 + w.abs())));
            }
            for &v in got.as_slice() {
                assert!([r0, r1].iter().any(|w| (v - w).abs() < 1e-6 * (1.0 + w.abs())));
            }
        }
    }

    #[test]
    fn solve_poly_extreme_inputs_do_not_crash() {
        let big = f64::MAX;
        let tiny = f64::from_bits(1);
        let cases: [&[f64]; 6] = [
            &[big, big, big],
            &[tiny, tiny, tiny],
            &[big, tiny, big, tiny],
            &[1.0, 0.0, 0.0, 0.0, tiny],
            &[-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e-300],
            &[1e300, -1e-300, 1e300, 1e-300, 1.0],
        ];
        for c in cases.iter() {
            if let Some(r) = solve_poly(c) {
                assert!(r.as_slice().iter().all(|v| v.is_finite()));
                assert!(r.len() <= MAX_POLY_DEGREE);
            }
        }
    }
}
