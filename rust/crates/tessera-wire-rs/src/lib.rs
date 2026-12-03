//! The C ABI that `src/tessera/_wire_rs.py` loads with `ctypes`.
//!
//! Every entry point returns [`OK`] after it fills its output, [`BAD_ARGUMENT`] for a
//! pointer or length that breaks the contract, or [`PANICKED`]. The bridge raises on
//! anything but [`OK`]. No panic unwinds across this boundary.

pub mod engine;

use std::panic::{AssertUnwindSafe, catch_unwind};

/// Bumped whenever a signature below changes.
pub const ABI_VERSION: u32 = 2;
pub const OK: i32 = 0;
pub const PANICKED: i32 = 2;
pub const BAD_ARGUMENT: i32 = 3;

fn guard(body: impl FnOnce() -> Result<(), i32>) -> i32 {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => OK,
        Ok(Err(status)) => status,
        Err(_) => PANICKED,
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
        if out.is_null() || out_len != engine::WORDS {
            return Err(BAD_ARGUMENT);
        }
        // SAFETY: non-null, and the caller's contract gives `out_len` exclusive writable bytes.
        let out = unsafe { std::slice::from_raw_parts_mut(out, out_len) };
        engine::scale_classes(clip, out).ok_or(BAD_ARGUMENT)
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
        let mut out = vec![0u8; engine::WORDS + 1];
        let null = std::ptr::null_mut();
        assert_eq!(
            unsafe { twr_scale_classes(0, null, engine::WORDS) },
            BAD_ARGUMENT
        );
        assert_eq!(
            unsafe { twr_scale_classes(0, out.as_mut_ptr(), 3) },
            BAD_ARGUMENT
        );
        let long = engine::WORDS + 1;
        assert_eq!(
            unsafe { twr_scale_classes(0, out.as_mut_ptr(), long) },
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
        assert_eq!(out.get(127 * 256), Some(&engine::LEGAL_CANONICAL));
    }
}
