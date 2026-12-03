# API.md: index of public functions

Units: points. Geometry is `f64`. Updated every session (last: Task 3).

## math (src/math.rs)

### Constants
| Name | Value | Meaning |
|---|---|---|
| `EPS_DIST` | 1e-9 | default distance tolerance (points) |
| `EPS_ANGLE` | 1e-12 | default angle tolerance (radians) |
| `EPS_AREA` | 1e-12 | default area tolerance (square points) |
| `EPS_REL` | 1e-12 | relative tolerance used by `approx_eq` |
| `COORD_LIMIT` | 1e9 | largest \|coordinate\| handled accurately; larger finite values must not crash |

### Free functions
- `min_f64(a: f64, b: f64) -> f64`: NaN-ignoring; equal values (incl. +-0) return `a`
- `max_f64(a: f64, b: f64) -> f64`: same rules
- `clamp(x: f64, lo: f64, hi: f64) -> f64`: never panics; `lo > hi` returns `lo`; NaN `x` returned as is
- `approx_eq(a: f64, b: f64, abs_tol: f64) -> bool`: absolute or `EPS_REL` relative; NaN/mismatched inf false
- `approx_zero(a: f64, tol: f64) -> bool`
- `lerp(a: f64, b: f64, t: f64) -> f64`: exact at `t = 0` and `t = 1`; `t` not clamped
- `safe_div(n: f64, d: f64) -> Option<f64>`: `None` if `d == 0` or result not finite
- `hypot(x: f64, y: f64) -> f64`: overflow/underflow safe; NaN if any NaN; inf if any inf

### `Vec2 { x: f64, y: f64 }` (Copy, Default, PartialEq exact)
- `Vec2::ZERO`, `Vec2::new(x, y)`
- `dot(self, o) -> f64`, `cross(self, o) -> f64` (not robust; use `orient2d` for decisions)
- `length_sq(self) -> f64`, `length(self) -> f64`, `distance(self, o) -> f64`, `distance_sq(self, o) -> f64`
- `try_normalize(self, min_len: f64) -> Option<Vec2>`, `normalized(self) -> Option<Vec2>`
- `perp(self) -> Vec2` (90 degrees counter-clockwise, y up)
- `lerp(self, o, t) -> Vec2`, `midpoint(self, o) -> Vec2`
- `min(self, o)`, `max(self, o)`, `abs(self)` (component-wise)
- `is_finite(self) -> bool`, `is_sane(self) -> bool` (finite and within `COORD_LIMIT`)
- `approx_eq(self, o, abs_tol: f64) -> bool`
- Operators: `Vec2 + Vec2`, `Vec2 - Vec2`, `-Vec2`, `Vec2 * f64`, `f64 * Vec2`, `Vec2 / f64`, `+=`, `-=`, `*= f64`

### `Rect { min: Vec2, max: Vec2 }` (Copy, PartialEq exact; edges inclusive)
- `Rect::EMPTY` (identity for `union`)
- `Rect::new(x0, y0, x1, y1) -> Rect`, `Rect::from_corners(a: Vec2, b: Vec2) -> Rect` (any corner order; NaN gives EMPTY)
- `Rect::from_points(points: &[Vec2]) -> Rect` (non-finite points ignored)
- `is_empty(&self) -> bool`
- `width(&self) -> f64`, `height(&self) -> f64`, `area(&self) -> f64` (0 when empty)
- `center(&self) -> Option<Vec2>`
- `include_point(&mut self, p: Vec2)` (non-finite ignored), `include_rect(&mut self, other: &Rect)`
- `union(&self, other: &Rect) -> Rect`, `intersection(&self, other: &Rect) -> Rect` (disjoint gives EMPTY; touching is non-empty)
- `intersects(&self, other: &Rect) -> bool`
- `contains_point(&self, p: Vec2) -> bool`, `contains_rect(&self, other: &Rect) -> bool`
- `inflate(&self, d: f64) -> Rect` (negative shrinks; inversion or NaN gives EMPTY)
- `translate(&self, v: Vec2) -> Rect`

### Orientation predicate (exact sign)
- `enum Orientation { Clockwise, Collinear, CounterClockwise }` (Copy, Eq): `sign(self) -> i32` (-1, 0, 1), `reversed(self) -> Orientation`
- `orient2d(a: Vec2, b: Vec2, c: Vec2) -> f64`: sign of `(a-c) x (b-c)`, exact for the given `f64` inputs, no tolerance. `> 0` counter-clockwise (`c` left of `a -> b`, y up), `< 0` clockwise, exactly `0.0` collinear (incl. coincident points). Magnitude is approximate (saturates at `f64::MAX` / smallest subnormal); decide on the sign only. NaN if any coordinate is NaN or infinite. Sign exact when every non-zero coordinate is at least ~2^-400 of the largest |coordinate|; huge/tiny input is rescaled by powers of two so it cannot overflow. Never panics. Adaptive: cheap filter first, exact expansion only when near-degenerate.
- `orientation(a: Vec2, b: Vec2, c: Vec2) -> Option<Orientation>`: same test; `None` if any coordinate is not finite
- `diff_of_products(a: f64, b: f64, c: f64, d: f64) -> f64`: `a*b - c*d` with exactly computed products (within a few ulps; exact when the result is representable). Plain formula if an input is not finite or |input| > 1e150.

### `Affine { a, b, c, d, e, f }` (Copy, PartialEq exact; `Default` = identity)
Layout as PDF/SVG `[a b c d e f]`: `x' = a*x + c*y + e`, `y' = b*x + d*y + f`; `e`, `f` in points. Positive rotation is counter-clockwise (y up).
- `Affine::IDENTITY`, `Affine::new(a, b, c, d, e, f)`
- `Affine::translation(v: Vec2)`, `Affine::scale(sx, sy)` (not validated), `Affine::scale_about(sx, sy, center: Vec2)`, `Affine::shear(kx, ky)` (`x' = x + kx*y`, `y' = y + ky*x`, factors not angles)
- `Affine::rotation_cos_sin(cos, sin) -> Option<Affine>`: rotation about origin, pair normalized; `None` if zero-length or not finite. `Affine::rotation_about_cos_sin(cos, sin, center: Vec2) -> Option<Affine>`. `Affine::rotation(angle: f64) -> Option<Affine>`: counter-clockwise about the origin, angle in radians, via deterministic `sin_cos`; `None` if the angle is NaN, infinite or `|angle| > TRIG_MAX_ARG`. `Affine::rotation_about(angle: f64, center: Vec2) -> Option<Affine>`: same about `center` (points).
- `apply(&self, p: Vec2) -> Vec2` (points), `apply_vector(&self, v: Vec2) -> Vec2` (no translation)
- `then(&self, next: &Affine) -> Affine`: applies `self` first, then `next`
- `determinant(&self) -> f64` (exact products), `determinant_sign(&self) -> Option<i32>` (exact; `None` if not finite), `is_orientation_reversing(&self) -> bool` (exact `det < 0`)
- `inverse(&self) -> Option<Affine>`: `None` if exactly singular, not finite, or determinant/inverse under- or overflows; near-singular invertible gives `Some` with large entries. `is_invertible(&self) -> bool`
- `is_finite(&self) -> bool`, `is_identity(&self) -> bool` (exact), `translation_part(&self) -> Vec2`, `approx_eq(&self, o: &Affine, abs_tol: f64) -> bool`
- `to_array(&self) -> [f64; 6]`, `Affine::from_array([f64; 6]) -> Affine`, `Affine::from_slice(&[f64]) -> Option<Affine>` (length must be 6); order `[a, b, c, d, e, f]`
- `transform_rect(&self, r: &Rect) -> Rect`: bounds of the transformed corners; `Rect::EMPTY` if `r` is empty or any corner is not finite
- Operators: `Affine * Affine` (matrix product: right operand acts first, so `(n * m).apply(p) == n.apply(m.apply(p))`), `Affine * Vec2` (= `apply`)

### Deterministic elementary functions (own code, no libm; bit-identical on every device)
Only `+ - * /`, `sqrt`, `floor` and bit operations are used. Accuracy is about 1-2 ulp unless noted.
- Constants: `PI`, `FRAC_PI_2`, `TAU` (radians); `TRIG_MAX_ARG` = 1e8 (largest `|x|` accepted by `sin`/`cos`)
- `sin(x: f64) -> f64`, `cos(x: f64) -> f64`, `sin_cos(x: f64) -> (f64, f64)`: `x` in radians; NaN if `x` is NaN, infinite or `|x| > TRIG_MAX_ARG`; `sin(-0.0)` is `-0.0`
- `atan(x: f64) -> f64`: radians in `[-pi/2, pi/2]`; `atan(+-inf) = +-pi/2`
- `atan2(y: f64, x: f64) -> f64`: radians in `[-pi, pi]`; C99 special cases (signed zeros, infinities); NaN if either is NaN; ratio under/overflow safe
- `exp(x: f64) -> f64`: overflows to `+inf` above about 709.78, gives subnormals down to about -745, `0.0` below
- `ln(x: f64) -> f64`: natural log; `ln(+-0.0) = -inf`, NaN for negative or NaN; subnormal input handled
- `pow(x: f64, y: f64) -> f64`: C99 special cases (`pow(x, 0) = 1`, `pow(1, y) = 1`); negative base only with an integer exponent, else NaN; accuracy about 1e-15 relative for integer `|y| <= 16`, about 1e-16 * (1 + `|y ln x|`) otherwise; may be off by a few ulps of `y ln|x|` at the overflow edge

### Polynomial root solvers (real roots only)
- `MAX_POLY_DEGREE` = 8
- `Roots` (Copy, fixed capacity, no allocation): `Roots::EMPTY`, `as_slice(&self) -> &[f64]` (ascending, no duplicates), `len(&self) -> usize`, `is_empty(&self) -> bool`
- `solve_quadratic(a: f64, b: f64, c: f64) -> Roots`: roots of `a x^2 + b x + c`; cancellation-free, scaled against overflow/underflow; a leading zero lowers the degree; double root reported once; roots that overflow `f64` are dropped; non-finite input gives empty
- `solve_cubic(a, b, c, d) -> Roots`, `solve_quartic(a, b, c, d, e) -> Roots`: highest power first; use `solve_poly`
- `solve_poly(coeffs: &[f64]) -> Option<Roots>`: `coeffs[0] + coeffs[1] x + ...` (ascending powers, unitless), all real roots; `None` if a coefficient is NaN/infinite or the degree exceeds `MAX_POLY_DEGREE` (exactly-zero leading coefficients are dropped first); zero polynomial and constants give `Some` empty. Method: derivative bracketing plus bit bisection (closed form only for degree <= 2). Roots within about 1e-8 relative of a multiple root may merge. No fill rule applies.
- `solve_poly_in(coeffs: &[f64], lo: f64, hi: f64) -> Option<Roots>`: same, only roots in `[lo, hi]` (infinite bounds allowed; `lo > hi` gives empty; NaN bound gives `None`)

## lib (src/lib.rs): C ABI
All functions return `i32` codes where noted: `0 = OK`, negative = error.
Error codes: `ERR_NULL = -1`, `ERR_BAD_LENGTH = -2`, `ERR_NON_FINITE = -3`, `ERR_ALLOC = -4`, `ERR_EMPTY_INPUT = -5`, `ERR_MISALIGNED = -6`.

- `engine_abi_version() -> u32`: currently 1
- `engine_alloc(len: usize) -> *mut u8`: zeroed bytes; null if `len == 0` or failure
- `engine_free(ptr: *mut u8, len: usize)`: `len` must equal the allocation length; null is a no-op
- `engine_alloc_f64(count: usize) -> *mut f64`: zeroed, 8-byte aligned; null if `count == 0` or failure
- `engine_free_f64(ptr: *mut f64, count: usize)`: `count` must equal the allocation count; null is a no-op
- `engine_bounds_of_points(points: *const f64, n_points: usize, out: *mut f64) -> i32`: `points` = `2*n_points` f64 (x, y pairs, points); `out` = 4 f64 (min x, min y, max x, max y); nothing written on error
