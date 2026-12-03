# API.md: index of public functions

Units: points. Geometry is `f64`. Updated every session (last: Task 2).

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
- `Affine::rotation_cos_sin(cos, sin) -> Option<Affine>`: rotation about origin, pair normalized; `None` if zero-length or not finite. `Affine::rotation_about_cos_sin(cos, sin, center: Vec2) -> Option<Affine>`. (Angle-based rotation arrives with own sin/cos, Task 3.)
- `apply(&self, p: Vec2) -> Vec2` (points), `apply_vector(&self, v: Vec2) -> Vec2` (no translation)
- `then(&self, next: &Affine) -> Affine`: applies `self` first, then `next`
- `determinant(&self) -> f64` (exact products), `determinant_sign(&self) -> Option<i32>` (exact; `None` if not finite), `is_orientation_reversing(&self) -> bool` (exact `det < 0`)
- `inverse(&self) -> Option<Affine>`: `None` if exactly singular, not finite, or determinant/inverse under- or overflows; near-singular invertible gives `Some` with large entries. `is_invertible(&self) -> bool`
- `is_finite(&self) -> bool`, `is_identity(&self) -> bool` (exact), `translation_part(&self) -> Vec2`, `approx_eq(&self, o: &Affine, abs_tol: f64) -> bool`
- `to_array(&self) -> [f64; 6]`, `Affine::from_array([f64; 6]) -> Affine`, `Affine::from_slice(&[f64]) -> Option<Affine>` (length must be 6); order `[a, b, c, d, e, f]`
- `transform_rect(&self, r: &Rect) -> Rect`: bounds of the transformed corners; `Rect::EMPTY` if `r` is empty or any corner is not finite
- Operators: `Affine * Affine` (matrix product: right operand acts first, so `(n * m).apply(p) == n.apply(m.apply(p))`), `Affine * Vec2` (= `apply`)

## lib (src/lib.rs): C ABI
All functions return `i32` codes where noted: `0 = OK`, negative = error.
Error codes: `ERR_NULL = -1`, `ERR_BAD_LENGTH = -2`, `ERR_NON_FINITE = -3`, `ERR_ALLOC = -4`, `ERR_EMPTY_INPUT = -5`, `ERR_MISALIGNED = -6`.

- `engine_abi_version() -> u32`: currently 1
- `engine_alloc(len: usize) -> *mut u8`: zeroed bytes; null if `len == 0` or failure
- `engine_free(ptr: *mut u8, len: usize)`: `len` must equal the allocation length; null is a no-op
- `engine_alloc_f64(count: usize) -> *mut f64`: zeroed, 8-byte aligned; null if `count == 0` or failure
- `engine_free_f64(ptr: *mut f64, count: usize)`: `count` must equal the allocation count; null is a no-op
- `engine_bounds_of_points(points: *const f64, n_points: usize, out: *mut f64) -> i32`: `points` = `2*n_points` f64 (x, y pairs, points); `out` = 4 f64 (min x, min y, max x, max y); nothing written on error
