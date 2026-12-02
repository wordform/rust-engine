# API.md: index of public functions

Units: points. Geometry is `f64`. Updated every session (last: Task 1).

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
- `dot(self, o) -> f64`, `cross(self, o) -> f64` (not robust; see Task 2)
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

## lib (src/lib.rs): C ABI
All functions return `i32` codes where noted: `0 = OK`, negative = error.
Error codes: `ERR_NULL = -1`, `ERR_BAD_LENGTH = -2`, `ERR_NON_FINITE = -3`, `ERR_ALLOC = -4`, `ERR_EMPTY_INPUT = -5`, `ERR_MISALIGNED = -6`.

- `engine_abi_version() -> u32`: currently 1
- `engine_alloc(len: usize) -> *mut u8`: zeroed bytes; null if `len == 0` or failure
- `engine_free(ptr: *mut u8, len: usize)`: `len` must equal the allocation length; null is a no-op
- `engine_alloc_f64(count: usize) -> *mut f64`: zeroed, 8-byte aligned; null if `count == 0` or failure
- `engine_free_f64(ptr: *mut f64, count: usize)`: `count` must equal the allocation count; null is a no-op
- `engine_bounds_of_points(points: *const f64, n_points: usize, out: *mut f64) -> i32`: `points` = `2*n_points` f64 (x, y pairs, points); `out` = 4 f64 (min x, min y, max x, max y); nothing written on error
