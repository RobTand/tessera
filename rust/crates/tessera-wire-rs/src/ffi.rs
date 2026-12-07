//! The C ABI that `src/tessera/_wire_rs.py` loads with `ctypes`.
//!
//! Every entry point returns [`OK`] after it fills its output, [`BAD_ARGUMENT`] for a
//! pointer or length that breaks the contract, or [`PANICKED`]. The bridge raises on
//! anything but [`OK`]. No panic unwinds across this boundary.
//!
//! This is the only module that may use `unsafe`: each block turns a checked pointer and
//! extent into a slice, and every engine module forbids `unsafe` outright.
#![allow(unsafe_code)]

use crate::engine;
use std::mem::MaybeUninit;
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

/// `BAD_ARGUMENT` unless `len` `T`s at `ptr` are a valid extent: non-null, aligned, at most
/// `isize::MAX` bytes, and not past the end of the address space. Every product and sum is
/// checked, never saturated.
fn require_extent<T>(ptr: *const T, len: usize) -> Result<(), i32> {
    let bytes = len
        .checked_mul(size_of::<T>())
        .filter(|&bytes| bytes <= isize::MAX.unsigned_abs());
    let fits = bytes.is_some_and(|bytes| ptr.addr().checked_add(bytes).is_some());
    if ptr.is_null() || ptr.align_offset(align_of::<T>()) != 0 || !fits {
        return Err(BAD_ARGUMENT);
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "C" fn twr_abi_version() -> u32 {
    ABI_VERSION
}

/// `scale_codec.classify_group(base, refinement, clip)` for all 65,536 words, as digest
/// ordinals in ascending `(base, refinement)` order, into `out[out_len]`.
///
/// # Safety
/// `out` addresses `out_len` writable, possibly uninitialized bytes that nothing else reads or
/// writes during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn twr_scale_classes(clip: i32, out: *mut u8, out_len: usize) -> i32 {
    guard(|| {
        require_extent(out.cast_const(), out_len)?;
        if out_len != engine::WORDS {
            return Err(BAD_ARGUMENT);
        }
        // SAFETY: `require_extent` checked the pointer and extent; the caller's contract makes
        // the `out_len` bytes writable and exclusive to this call. They may be uninitialized,
        // so they are viewed as `MaybeUninit<u8>` and only ever written.
        let out = unsafe { std::slice::from_raw_parts_mut(out.cast::<MaybeUninit<u8>>(), out_len) };
        for (slot, class) in out.iter_mut().zip(engine::scale_classes(clip)) {
            slot.write(class);
        }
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

    #[test]
    fn uninitialized_output_storage_is_only_written() {
        let mut out: Vec<u8> = Vec::with_capacity(engine::WORDS);
        let spare = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
        assert_eq!(unsafe { twr_scale_classes(0, spare, engine::WORDS) }, OK);
        // SAFETY: the call above initialized all `WORDS` bytes.
        unsafe { out.set_len(engine::WORDS) };
        assert_eq!(out, engine::scale_classes(0).collect::<Vec<u8>>());
    }

    #[test]
    fn extents_are_checked_without_saturating() {
        let end = std::ptr::without_provenance::<u8>(usize::MAX - 10);
        assert_eq!(require_extent(end, engine::WORDS), Err(BAD_ARGUMENT));
        assert_eq!(require_extent(end, 10), Ok(()));
        let word = std::ptr::without_provenance::<u32>(4);
        assert_eq!(require_extent(word, usize::MAX / 2), Err(BAD_ARGUMENT));
        let misaligned = std::ptr::without_provenance::<u32>(6);
        assert_eq!(require_extent(misaligned, 1), Err(BAD_ARGUMENT));
        let over = isize::MAX.unsigned_abs() / 4 + 1;
        assert_eq!(require_extent(word, over), Err(BAD_ARGUMENT));
        assert_eq!(require_extent(word, 1), Ok(()));
    }
}
