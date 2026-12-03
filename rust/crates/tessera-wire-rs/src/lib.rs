//! The C ABI that `src/tessera/_wire_rs.py` loads with `ctypes`.
//!
//! Every entry point returns [`OK`] after it fills its output, [`REFUSED`] when the input
//! leaves the domain the engine reproduces exactly (the caller then runs the Python
//! reference), [`BAD_ARGUMENT`] for a pointer or length that breaks the contract, or
//! [`PANICKED`]. The last two are defects, and the bridge raises on them. No panic unwinds
//! across this boundary.

pub mod engine;

use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Bumped whenever a signature below changes.
pub const ABI_VERSION: u32 = 1;
pub const OK: i32 = 0;
pub const REFUSED: i32 = 1;
pub const PANICKED: i32 = 2;
pub const BAD_ARGUMENT: i32 = 3;

fn guard(body: impl FnOnce() -> Result<(), i32>) -> i32 {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => OK,
        Ok(Err(status)) => status,
        Err(_) => PANICKED,
    }
}

/// The byte range `[ptr, ptr + len * size_of::<T>())`, or `BAD_ARGUMENT` for a null or
/// misaligned pointer, or for an extent past `isize::MAX` or the end of the address space.
fn span<T>(ptr: *const T, len: usize) -> Result<(usize, usize), i32> {
    let bytes = len
        .checked_mul(size_of::<T>())
        .filter(|&b| isize::try_from(b).is_ok());
    let start = ptr.addr();
    match bytes.and_then(|b| start.checked_add(b).map(|end| (start, end))) {
        Some(range) if !ptr.is_null() && ptr.is_aligned() => Ok(range),
        _ => Err(BAD_ARGUMENT),
    }
}

fn disjoint(a: (usize, usize), b: (usize, usize)) -> Result<(), i32> {
    if a.1 <= b.0 || b.1 <= a.0 {
        Ok(())
    } else {
        Err(BAD_ARGUMENT)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn twr_abi_version() -> u32 {
    ABI_VERSION
}

/// `scale_codec.classify_group(base, refinement, clip)` for all 65,536 words, as digest
/// ordinals in ascending `(base, refinement)` order, into `out[out_len]`.
///
/// # Safety
/// `out` addresses `out_len` writable bytes that nothing else reads or writes during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn twr_scale_classes(clip: i32, out: *mut u8, out_len: usize) -> i32 {
    guard(|| {
        span(out.cast_const(), out_len)?;
        if out_len != engine::WORDS {
            return Err(BAD_ARGUMENT);
        }
        // SAFETY: `span` checked the pointer; the caller's contract gives the extent.
        let out = unsafe { std::slice::from_raw_parts_mut(out, out_len) };
        engine::scale_classes(clip, out).ok_or(BAD_ARGUMENT)
    })
}

/// `sum(trellis.body_bits(rate, steps, span) for rate in rates[:n])` into `*out`.
///
/// # Safety
/// `rates` addresses `n` readable `i64`s (it may be null when `n` is 0) and `out` one
/// writable `i64` outside them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn twr_body_bits_sum(
    rates: *const i64,
    n: usize,
    steps: i64,
    span_: i64,
    out: *mut i64,
) -> i32 {
    guard(|| {
        let written = span(out.cast_const(), 1)?;
        let rates = match n {
            0 => &[][..],
            _ => {
                disjoint(span(rates, n)?, written)?;
                // SAFETY: `span` checked the pointer; the caller's contract gives the extent.
                unsafe { std::slice::from_raw_parts(rates, n) }
            }
        };
        let total = engine::body_bits_sum(rates, steps, span_).ok_or(REFUSED)?;
        // SAFETY: `span` checked `out`, and it lies outside `rates`.
        unsafe { out.write(total) };
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::panic)]
    fn a_panic_is_a_status_not_an_unwind() {
        assert_eq!(guard(|| panic!("engine defect")), PANICKED);
    }

    #[test]
    fn bad_pointers_and_lengths_are_refused_by_name() {
        let mut out = vec![0u8; engine::WORDS];
        assert_eq!(
            unsafe { twr_scale_classes(0, std::ptr::null_mut(), engine::WORDS) },
            BAD_ARGUMENT
        );
        assert_eq!(
            unsafe { twr_scale_classes(0, out.as_mut_ptr(), 3) },
            BAD_ARGUMENT
        );
        assert_eq!(
            unsafe { twr_scale_classes(0, out.as_mut_ptr(), usize::MAX) },
            BAD_ARGUMENT
        );
        assert_eq!(
            unsafe { twr_scale_classes(0, out.as_mut_ptr(), engine::WORDS) },
            OK
        );

        let mut cells = [2i64, 2, 0];
        let base = cells.as_mut_ptr();
        let mut total = 0i64;
        assert_eq!(unsafe { twr_body_bits_sum(base, 2, 8, 1, &mut total) }, OK);
        assert_eq!(total, 32);
        assert_eq!(
            unsafe { twr_body_bits_sum(std::ptr::null(), 0, 8, 1, &mut total) },
            OK
        );
        assert_eq!(total, 0);
        assert_eq!(
            unsafe { twr_body_bits_sum(std::ptr::null(), 2, 8, 1, &mut total) },
            BAD_ARGUMENT
        );
        assert_eq!(
            unsafe { twr_body_bits_sum(base, 2, 8, 1, std::ptr::null_mut()) },
            BAD_ARGUMENT
        );
        assert_eq!(
            unsafe { twr_body_bits_sum(base, 2, 8, 1, base.wrapping_add(1)) },
            BAD_ARGUMENT
        );
        assert_eq!(
            unsafe { twr_body_bits_sum(base, 2, 8, 1, base.wrapping_add(2)) },
            OK
        );
        assert_eq!(
            unsafe { twr_body_bits_sum(base, 2, 7, 2, &mut total) },
            REFUSED
        );
        let misaligned = base.cast::<u8>().wrapping_add(1).cast::<i64>();
        assert_eq!(
            unsafe { twr_body_bits_sum(misaligned, 1, 8, 1, &mut total) },
            BAD_ARGUMENT
        );
    }
}
