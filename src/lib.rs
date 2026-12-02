//! MODULE: lib
//! PURPOSE: Crate root: module list and the small C ABI used by the WASM host.
//! PUBLIC API:
//!   mod math                                   see src/math.rs
//!   mod abi (extern "C", flat buffers, i32 error codes, 0 = OK):
//!     engine_abi_version() -> u32
//!     engine_alloc(len_bytes) -> *mut u8        engine_free(ptr, len_bytes)
//!     engine_alloc_f64(count) -> *mut f64       engine_free_f64(ptr, count)
//!     engine_bounds_of_points(points, n_points, out) -> i32
//!         points: 2*n_points f64 (x,y in points); out: 4 f64 (min x, min y, max x, max y)
//!     consts OK, ERR_NULL, ERR_BAD_LENGTH, ERR_NON_FINITE, ERR_ALLOC, ERR_EMPTY_INPUT,
//!            ERR_MISALIGNED
//! DEPENDS ON: math
//! STATUS / KNOWN LIMITS: Task 1: only memory helpers and one demo call. The real
//!   C ABI (paths, booleans, documents, tools) arrives in Tasks 74-76.
//!   Panics are not expected; release profile uses panic = "abort".
//! CHANGELOG:
//!   Task 1: created crate root, alloc/free helpers, engine_bounds_of_points.

#![deny(unsafe_code)]

pub mod math;

/// C ABI. This is the only place in the crate allowed to use `unsafe`.
/// Every `unsafe` block carries a `// SAFETY:` comment.
/// Error codes are negative; 0 means success.
#[allow(unsafe_code)]
pub mod abi {
    use crate::math::{Rect, Vec2};

    /// ABI version, bumped whenever an exported signature changes.
    pub const ABI_VERSION: u32 = 1;

    pub const OK: i32 = 0;
    /// A required pointer was null.
    pub const ERR_NULL: i32 = -1;
    /// A length or count is too large to describe a valid buffer.
    pub const ERR_BAD_LENGTH: i32 = -2;
    /// Input contained NaN or infinity.
    pub const ERR_NON_FINITE: i32 = -3;
    /// Allocation failed.
    pub const ERR_ALLOC: i32 = -4;
    /// Input contained no data.
    pub const ERR_EMPTY_INPUT: i32 = -5;
    /// A pointer was not aligned for f64.
    pub const ERR_MISALIGNED: i32 = -6;

    /// Allocate a zeroed buffer of `count` items. Null for `count == 0` or failure.
    /// The buffer is a boxed slice whose length equals `count`, so it can be
    /// released with `free_buf` given the same `count`.
    fn alloc_buf<T: Copy + Default>(count: usize) -> *mut T {
        if count == 0 {
            return core::ptr::null_mut();
        }
        let mut v: Vec<T> = Vec::new();
        if v.try_reserve_exact(count).is_err() {
            return core::ptr::null_mut();
        }
        v.resize(count, T::default());
        let boxed: Box<[T]> = v.into_boxed_slice();
        Box::into_raw(boxed) as *mut T
    }

    /// Release a buffer from `alloc_buf`. Null or `count == 0` is a no-op.
    ///
    /// # Safety
    /// `ptr` must come from `alloc_buf::<T>(count)` with the same `count`, and
    /// must not have been freed already.
    unsafe fn free_buf<T>(ptr: *mut T, count: usize) {
        if ptr.is_null() || count == 0 {
            return;
        }
        // SAFETY: the caller guarantees `ptr` and `count` describe a live boxed
        // slice created by `alloc_buf`, so rebuilding the Box is sound and the
        // allocator layout matches.
        unsafe {
            drop(Box::from_raw(core::ptr::slice_from_raw_parts_mut(ptr, count)));
        }
    }

    /// Returns `ABI_VERSION`.
    #[no_mangle]
    pub extern "C" fn engine_abi_version() -> u32 {
        ABI_VERSION
    }

    /// Allocate `len` zeroed bytes. Returns null if `len == 0` or allocation fails.
    #[no_mangle]
    pub extern "C" fn engine_alloc(len: usize) -> *mut u8 {
        alloc_buf::<u8>(len)
    }

    /// Free a buffer from `engine_alloc`. Null or `len == 0` is a no-op.
    ///
    /// # Safety
    /// `ptr` must be null or come from `engine_alloc(len)` with the same `len`,
    /// and must not be freed twice.
    #[no_mangle]
    pub unsafe extern "C" fn engine_free(ptr: *mut u8, len: usize) {
        // SAFETY: forwarded from this function's own contract.
        unsafe { free_buf(ptr, len) }
    }

    /// Allocate `count` zeroed f64 values (8-byte aligned). Null if `count == 0`
    /// or allocation fails.
    #[no_mangle]
    pub extern "C" fn engine_alloc_f64(count: usize) -> *mut f64 {
        alloc_buf::<f64>(count)
    }

    /// Free a buffer from `engine_alloc_f64`. Null or `count == 0` is a no-op.
    ///
    /// # Safety
    /// `ptr` must be null or come from `engine_alloc_f64(count)` with the same
    /// `count`, and must not be freed twice.
    #[no_mangle]
    pub unsafe extern "C" fn engine_free_f64(ptr: *mut f64, count: usize) {
        // SAFETY: forwarded from this function's own contract.
        unsafe { free_buf(ptr, count) }
    }

    /// Bounding box of `n_points` points.
    /// `points` holds `2 * n_points` f64 (x0, y0, x1, y1, ...) in points.
    /// On success writes 4 f64 to `out` (min x, min y, max x, max y) and returns `OK`.
    /// On any error nothing is written. Returns `ERR_NULL`, `ERR_EMPTY_INPUT`,
    /// `ERR_BAD_LENGTH`, `ERR_MISALIGNED` or `ERR_NON_FINITE`.
    ///
    /// # Safety
    /// If non-null, `points` must be valid for reading `2 * n_points` f64 and
    /// `out` valid for writing 4 f64; the two ranges must not overlap.
    #[no_mangle]
    pub unsafe extern "C" fn engine_bounds_of_points(
        points: *const f64,
        n_points: usize,
        out: *mut f64,
    ) -> i32 {
        if points.is_null() || out.is_null() {
            return ERR_NULL;
        }
        if n_points == 0 {
            return ERR_EMPTY_INPUT;
        }
        if n_points > (isize::MAX as usize) / 16 {
            return ERR_BAD_LENGTH;
        }
        let align = core::mem::align_of::<f64>();
        if (points as usize) % align != 0 || (out as usize) % align != 0 {
            return ERR_MISALIGNED;
        }
        // SAFETY: non-null and aligned were checked above; the byte size
        // 16 * n_points is at most isize::MAX; the caller guarantees the memory
        // is readable for 2 * n_points f64 for the duration of this call.
        let data = unsafe { core::slice::from_raw_parts(points, n_points * 2) };
        let mut r = Rect::EMPTY;
        for pair in data.chunks_exact(2) {
            let p = Vec2::new(pair[0], pair[1]);
            if !p.is_finite() {
                return ERR_NON_FINITE;
            }
            r.include_point(p);
        }
        // SAFETY: `out` is non-null and aligned (checked above) and the caller
        // guarantees it is writable for 4 f64 and does not overlap `points`.
        let dst = unsafe { core::slice::from_raw_parts_mut(out, 4) };
        dst[0] = r.min.x;
        dst[1] = r.min.y;
        dst[2] = r.max.x;
        dst[3] = r.max.y;
        OK
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::abi::*;

    #[test]
    fn abi_version_is_one() {
        assert_eq!(engine_abi_version(), 1);
    }

    #[test]
    fn alloc_free_bytes() {
        let p = engine_alloc(64);
        assert!(!p.is_null());
        // SAFETY: p points to 64 zeroed bytes from engine_alloc(64).
        unsafe {
            assert_eq!(*p, 0);
            *p.add(63) = 7;
            assert_eq!(*p.add(63), 7);
            engine_free(p, 64);
        }
    }

    #[test]
    fn alloc_free_f64_is_aligned() {
        let p = engine_alloc_f64(10);
        assert!(!p.is_null());
        assert_eq!((p as usize) % core::mem::align_of::<f64>(), 0);
        // SAFETY: p points to 10 zeroed f64 from engine_alloc_f64(10).
        unsafe {
            assert_eq!(*p.add(9), 0.0);
            *p.add(9) = 1.5;
            assert_eq!(*p.add(9), 1.5);
            engine_free_f64(p, 10);
        }
    }

    #[test]
    fn alloc_edge_cases() {
        assert!(engine_alloc(0).is_null());
        assert!(engine_alloc_f64(0).is_null());
        assert!(engine_alloc(usize::MAX).is_null());
        assert!(engine_alloc_f64(usize::MAX).is_null());
        // SAFETY: freeing null / zero length is documented as a no-op.
        unsafe {
            engine_free(core::ptr::null_mut(), 10);
            engine_free_f64(core::ptr::null_mut(), 10);
            engine_free(core::ptr::null_mut(), 0);
        }
    }

    #[test]
    fn bounds_ok() {
        let pts = [1.0, 2.0, -3.0, 5.0, 4.0, -1.0];
        let mut out = [0.0f64; 4];
        // SAFETY: pts has 6 f64 (3 points), out has 4 f64, no overlap.
        let rc = unsafe { engine_bounds_of_points(pts.as_ptr(), 3, out.as_mut_ptr()) };
        assert_eq!(rc, OK);
        assert_eq!(out, [-3.0, -1.0, 4.0, 5.0]);
    }

    #[test]
    fn bounds_single_point() {
        let pts = [2.0, 3.0];
        let mut out = [0.0f64; 4];
        // SAFETY: valid buffers as documented.
        let rc = unsafe { engine_bounds_of_points(pts.as_ptr(), 1, out.as_mut_ptr()) };
        assert_eq!(rc, OK);
        assert_eq!(out, [2.0, 3.0, 2.0, 3.0]);
    }

    #[test]
    fn bounds_errors_write_nothing() {
        let pts = [1.0, 2.0, f64::NAN, 5.0];
        let mut out = [9.0f64; 4];
        // SAFETY: valid buffers; error paths must not write.
        unsafe {
            assert_eq!(
                engine_bounds_of_points(pts.as_ptr(), 2, out.as_mut_ptr()),
                ERR_NON_FINITE
            );
            assert_eq!(out, [9.0; 4]);
            assert_eq!(
                engine_bounds_of_points(core::ptr::null(), 2, out.as_mut_ptr()),
                ERR_NULL
            );
            assert_eq!(
                engine_bounds_of_points(pts.as_ptr(), 2, core::ptr::null_mut()),
                ERR_NULL
            );
            assert_eq!(
                engine_bounds_of_points(pts.as_ptr(), 0, out.as_mut_ptr()),
                ERR_EMPTY_INPUT
            );
            assert_eq!(
                engine_bounds_of_points(pts.as_ptr(), usize::MAX, out.as_mut_ptr()),
                ERR_BAD_LENGTH
            );
        }
        assert_eq!(out, [9.0; 4]);
    }

    #[test]
    fn bounds_rejects_infinity_and_misaligned() {
        let inf = [0.0, f64::INFINITY];
        let mut out = [0.0f64; 4];
        // SAFETY: valid buffers.
        let rc = unsafe { engine_bounds_of_points(inf.as_ptr(), 1, out.as_mut_ptr()) };
        assert_eq!(rc, ERR_NON_FINITE);

        let buf = [0.0f64; 8];
        // Deliberately misaligned pointer; the function must reject it before reading.
        let bad = (buf.as_ptr() as *const u8).wrapping_add(1) as *const f64;
        // SAFETY: the pointer is never dereferenced because alignment is checked first.
        let rc = unsafe { engine_bounds_of_points(bad, 1, out.as_mut_ptr()) };
        assert_eq!(rc, ERR_MISALIGNED);
    }
}
