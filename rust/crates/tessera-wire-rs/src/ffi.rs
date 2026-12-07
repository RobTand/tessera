//! The C ABI that `src/tessera/_wire_rs.py` loads with `ctypes`.
//!
//! Every entry point returns [`OK`] after it fills its output, [`DECLINED`] for an input
//! outside the domain the engine reproduces exactly (the bridge then runs the Python
//! reference, which raises its own message), [`BAD_ARGUMENT`] for a pointer or length that
//! breaks the contract, or [`PANICKED`]. The bridge raises on anything else. No panic
//! unwinds across this boundary.
//!
//! Every input is read-only and every output is an initialized, writable buffer that
//! overlaps no input. Each entry point turns every pointer into a checked byte range
//! ([`extent`]) and proves the output disjoint from every input ([`disjoint`]) before any
//! slice exists, so no `&[T]` ever aliases a `&mut [T]`.
//!
//! This is the only module that may use `unsafe`: each block turns a checked pointer and
//! extent into a slice, and every engine module forbids `unsafe` outright.
#![allow(unsafe_code)]

use crate::{body, engine, window};
use std::mem::MaybeUninit;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Bumped whenever a signature below changes.
pub const ABI_VERSION: u32 = 3;
pub const OK: i32 = 0;
pub const PANICKED: i32 = 2;
pub const BAD_ARGUMENT: i32 = 3;
pub const DECLINED: i32 = 4;

fn guard(body: impl FnOnce() -> Result<(), i32>) -> i32 {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => OK,
        Ok(Err(status)) => status,
        Err(_) => PANICKED,
    }
}

/// The byte range of `len` `T`s at `ptr`, or `BAD_ARGUMENT` unless they are a valid extent:
/// non-null, aligned, at most `isize::MAX` bytes, and not past the end of the address space.
/// Every product and sum is checked, never saturated. Only addresses are read: no slice yet.
fn extent<T>(ptr: *const T, len: usize) -> Result<Range<usize>, i32> {
    let start = ptr.addr();
    let end = len
        .checked_mul(size_of::<T>())
        .filter(|&bytes| bytes <= isize::MAX.unsigned_abs())
        .and_then(|bytes| start.checked_add(bytes));
    match end {
        Some(end) if !ptr.is_null() && ptr.align_offset(align_of::<T>()) == 0 => Ok(start..end),
        _ => Err(BAD_ARGUMENT),
    }
}

/// `BAD_ARGUMENT` when the output range `out` shares a byte with any of `inputs`.
fn disjoint(out: &Range<usize>, inputs: &[Range<usize>]) -> Result<(), i32> {
    // Two ranges share a byte exactly when the later start is before the earlier end; an
    // empty range shares none.
    let overlaps = inputs
        .iter()
        .any(|input| out.start.max(input.start) < out.end.min(input.end));
    if overlaps { Err(BAD_ARGUMENT) } else { Ok(()) }
}

/// `len` `T`s at `ptr`, read-only, once [`extent`] holds.
///
/// # Safety
/// The extent is readable and nothing writes it for `'a`.
unsafe fn view<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], i32> {
    extent(ptr, len)?;
    // SAFETY: the extent is checked above and readable by the caller's contract.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

/// `len` initialized `T`s at `ptr`, writable, once [`extent`] holds.
///
/// # Safety
/// The extent is initialized, writable and exclusive to the call for `'a`: [`disjoint`] has
/// shown that no input of the call overlaps it.
unsafe fn view_mut<'a, T>(ptr: *mut T, len: usize) -> Result<&'a mut [T], i32> {
    extent(ptr.cast_const(), len)?;
    // SAFETY: the extent is checked above; the caller's contract makes it writable and exclusive.
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

fn body_status(refusal: body::Refusal) -> i32 {
    match refusal {
        body::Refusal::Range => DECLINED,
        body::Refusal::Shape | body::Refusal::Width | body::Refusal::Overrun => BAD_ARGUMENT,
    }
}

fn window_status(refusal: window::Refusal) -> i32 {
    match refusal {
        window::Refusal::Domain => DECLINED,
        window::Refusal::Shape => BAD_ARGUMENT,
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
/// `out` addresses `out_len` writable, possibly uninitialized bytes that nothing else reads or
/// writes during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn twr_scale_classes(clip: i32, out: *mut u8, out_len: usize) -> i32 {
    guard(|| {
        extent(out.cast_const(), out_len)?;
        if out_len != engine::WORDS {
            return Err(BAD_ARGUMENT);
        }
        // SAFETY: `extent` checked the pointer and extent; the caller's contract makes
        // the `out_len` bytes writable and exclusive to this call. They may be uninitialized,
        // so they are viewed as `MaybeUninit<u8>` and only ever written.
        let out = unsafe { std::slice::from_raw_parts_mut(out.cast::<MaybeUninit<u8>>(), out_len) };
        for (slot, class) in out.iter_mut().zip(engine::scale_classes(clip)) {
            slot.write(class);
        }
        Ok(())
    })
}

/// `wire.unpack_body`'s CPU expansion: `rows x cols` fields, row-major, into `out`.
///
/// # Safety
/// Each input addresses its stated count of readable elements that nothing writes during
/// the call; `out` addresses `rows * cols` initialized bytes exclusive to the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn twr_unpack_body(
    plane: *const u8,
    plane_len: usize,
    rates: *const u8,
    cursors: *const u64,
    cols: usize,
    span: usize,
    rows: usize,
    out: *mut u8,
    out_len: usize,
) -> i32 {
    guard(|| {
        let inputs = [
            extent(plane, plane_len)?,
            extent(rates, cols)?,
            extent(cursors, cols)?,
        ];
        disjoint(&extent(out.cast_const(), out_len)?, &inputs)?;
        // SAFETY: each extent is the caller's, per this function's contract, and the output
        // overlaps no input.
        let (plane, rates, cursors, out) = unsafe {
            (
                view(plane, plane_len)?,
                view(rates, cols)?,
                view(cursors, cols)?,
                view_mut(out, out_len)?,
            )
        };
        body::unpack(plane, rates, cursors, span, rows, out).map_err(body_status)
    })
}

/// `wire.pack_body`'s CPU packing of `values` (`rows x cols`, row-major) into `out`.
///
/// # Safety
/// As [`twr_unpack_body`]: inputs readable and unwritten, `out` initialized and exclusive.
unsafe fn pack_body<T: body::Element>(
    values: *const T,
    rates: *const u8,
    cols: usize,
    span: usize,
    rows: usize,
    out: *mut u8,
    out_len: usize,
) -> i32 {
    guard(|| {
        let count = rows.checked_mul(cols).ok_or(BAD_ARGUMENT)?;
        let inputs = [extent(values, count)?, extent(rates, cols)?];
        disjoint(&extent(out.cast_const(), out_len)?, &inputs)?;
        // SAFETY: each extent is the caller's, per this function's contract, and the output
        // overlaps no input.
        let (values, rates, out) = unsafe {
            (
                view(values, count)?,
                view(rates, cols)?,
                view_mut(out, out_len)?,
            )
        };
        body::pack(values, rates, span, rows, out).map_err(body_status)
    })
}

/// [`pack_body`] over `uint8` values.
///
/// # Safety
/// As [`pack_body`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn twr_pack_body_u8(
    values: *const u8,
    rates: *const u8,
    cols: usize,
    span: usize,
    rows: usize,
    out: *mut u8,
    out_len: usize,
) -> i32 {
    // SAFETY: forwarded unchanged under the same contract.
    unsafe { pack_body(values, rates, cols, span, rows, out, out_len) }
}

/// [`pack_body`] over `int64` values.
///
/// # Safety
/// As [`pack_body`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn twr_pack_body_i64(
    values: *const i64,
    rates: *const u8,
    cols: usize,
    span: usize,
    rows: usize,
    out: *mut u8,
    out_len: usize,
) -> i32 {
    // SAFETY: forwarded unchanged under the same contract.
    unsafe { pack_body(values, rates, cols, span, rows, out, out_len) }
}

/// `decode._replay_window_codes`: `table[state]` of every position into `out`.
/// A null `start` is the pinned zero start state.
///
/// # Safety
/// Each input addresses its stated count of readable elements that nothing writes during
/// the call; `start` is null or addresses `cols` of them; `out` addresses `count`
/// initialized elements exclusive to the call.
#[allow(clippy::too_many_arguments)]
unsafe fn window_codes<T: Copy + Send + Sync>(
    bits: *const u8,
    count: usize,
    rates: *const u8,
    cols: usize,
    start: *const i64,
    window_bits: u32,
    table: *const T,
    table_len: usize,
    out: *mut T,
) -> i32 {
    guard(|| {
        let starts = if start.is_null() {
            0..0
        } else {
            extent(start, cols)?
        };
        let inputs = [
            extent(bits, count)?,
            extent(rates, cols)?,
            extent(table, table_len)?,
            starts,
        ];
        disjoint(&extent(out.cast_const(), count)?, &inputs)?;
        // SAFETY: each extent is the caller's, per this function's contract, and the output
        // overlaps no input.
        let (bits, rates, table, out) = unsafe {
            (
                view(bits, count)?,
                view(rates, cols)?,
                view(table, table_len)?,
                view_mut(out, count)?,
            )
        };
        let start = if start.is_null() {
            None
        } else {
            // SAFETY: a non-null start addresses `cols` elements, per the contract.
            Some(unsafe { view(start, cols)? })
        };
        window::window_codes(bits, rates, start, window_bits, table, out).map_err(window_status)
    })
}

/// [`window_codes`] into `uint8` codes.
///
/// # Safety
/// As [`window_codes`].
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn twr_window_codes_u8(
    bits: *const u8,
    count: usize,
    rates: *const u8,
    cols: usize,
    start: *const i64,
    window_bits: u32,
    table: *const u8,
    table_len: usize,
    out: *mut u8,
) -> i32 {
    // SAFETY: forwarded unchanged under the same contract.
    unsafe {
        window_codes(
            bits,
            count,
            rates,
            cols,
            start,
            window_bits,
            table,
            table_len,
            out,
        )
    }
}

/// [`window_codes`] into `int32` codes.
///
/// # Safety
/// As [`window_codes`].
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn twr_window_codes_i32(
    bits: *const u8,
    count: usize,
    rates: *const u8,
    cols: usize,
    start: *const i64,
    window_bits: u32,
    table: *const i32,
    table_len: usize,
    out: *mut i32,
) -> i32 {
    // SAFETY: forwarded unchanged under the same contract.
    unsafe {
        window_codes(
            bits,
            count,
            rates,
            cols,
            start,
            window_bits,
            table,
            table_len,
            out,
        )
    }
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
        assert_eq!(extent(end, engine::WORDS).map(drop), Err(BAD_ARGUMENT));
        assert_eq!(extent(end, 10).map(drop), Ok(()));
        let word = std::ptr::without_provenance::<u32>(4);
        assert_eq!(extent(word, usize::MAX / 2).map(drop), Err(BAD_ARGUMENT));
        let misaligned = std::ptr::without_provenance::<u32>(6);
        assert_eq!(extent(misaligned, 1).map(drop), Err(BAD_ARGUMENT));
        let over = isize::MAX.unsigned_abs() / 4 + 1;
        assert_eq!(extent(word, over).map(drop), Err(BAD_ARGUMENT));
        assert_eq!(extent(word, 1).map(drop), Ok(()));
    }

    #[test]
    fn overlap_range_and_domain_are_statuses() {
        let plane = [0xA5u8, 0x5A];
        let rates = [4u8];
        let cursors = [0u64];
        let mut out = [0u8; 4];
        let call = |out: *mut u8| unsafe {
            twr_unpack_body(
                plane.as_ptr(),
                2,
                rates.as_ptr(),
                cursors.as_ptr(),
                1,
                1,
                4,
                out,
                4,
            )
        };
        assert_eq!(call(out.as_mut_ptr()), OK);
        assert_eq!(out, [0xA, 0x5, 0x5, 0xA]);
        let mut shared = [0u8; 6];
        let base = shared.as_mut_ptr();
        // The output starts on the plane's last byte.
        let status = unsafe {
            twr_unpack_body(
                base,
                2,
                rates.as_ptr(),
                cursors.as_ptr(),
                1,
                1,
                4,
                base.wrapping_add(1),
                4,
            )
        };
        assert_eq!(status, BAD_ARGUMENT);
        let mut packed = [0u8; 1];
        let too_wide = [16u8];
        let status = unsafe {
            twr_pack_body_u8(
                too_wide.as_ptr(),
                rates.as_ptr(),
                1,
                1,
                1,
                packed.as_mut_ptr(),
                1,
            )
        };
        assert_eq!(status, DECLINED);
        let table = [7u8; 16];
        let zero_rate = [0u8];
        let mut codes = [0u8; 1];
        let status = unsafe {
            twr_window_codes_u8(
                [1u8].as_ptr(),
                1,
                zero_rate.as_ptr(),
                1,
                std::ptr::null(),
                4,
                table.as_ptr(),
                16,
                codes.as_mut_ptr(),
            )
        };
        assert_eq!(status, DECLINED);
        let status = unsafe {
            twr_window_codes_u8(
                [1u8].as_ptr(),
                1,
                rates.as_ptr(),
                1,
                std::ptr::null(),
                4,
                table.as_ptr(),
                16,
                codes.as_mut_ptr(),
            )
        };
        assert_eq!((status, codes), (OK, [7]));
    }

    #[test]
    fn an_output_overlapping_any_input_is_refused_before_a_slice_exists() {
        assert_eq!(disjoint(&(4..8), &[0..4, 8..9, 5..5]), Ok(()));
        assert_eq!(disjoint(&(6..6), &[0..9, 6..6]), Ok(()));
        assert_eq!(disjoint(&(4..8), &[0..5, 9..9]), Err(BAD_ARGUMENT));
        assert_eq!(disjoint(&(4..8), &[0..1, 7..20]), Err(BAD_ARGUMENT));
        // Pack: the output is the values' own bytes.
        let mut values = [1u8, 2, 3, 0];
        let rates = [4u8, 4];
        let base = values.as_mut_ptr();
        let status = unsafe { twr_pack_body_u8(base, rates.as_ptr(), 2, 1, 2, base, 2) };
        assert_eq!(status, BAD_ARGUMENT);
        assert_eq!(values, [1, 2, 3, 0]);
        // Window: the output overlaps the table, then the start states.
        let mut table = [5u8; 18];
        let bits = [1u8, 0];
        let rates = [1u8, 1];
        let t = table.as_mut_ptr();
        let status = unsafe {
            twr_window_codes_u8(
                bits.as_ptr(),
                2,
                rates.as_ptr(),
                2,
                std::ptr::null(),
                4,
                t,
                16,
                t.wrapping_add(15),
            )
        };
        assert_eq!(status, BAD_ARGUMENT);
        let mut starts = [0i64, 0, 0];
        let st = starts.as_mut_ptr();
        let status = unsafe {
            twr_window_codes_i32(
                bits.as_ptr(),
                2,
                rates.as_ptr(),
                2,
                st.cast_const(),
                4,
                [9i32; 16].as_ptr(),
                16,
                st.wrapping_add(1).cast::<i32>(),
            )
        };
        assert_eq!(status, BAD_ARGUMENT);
        assert_eq!(starts, [0, 0, 0]);
    }

    #[test]
    fn empty_geometry_is_served_without_dispatch() {
        let rates = [4u8, 4];
        let cursors = [0u64, 0];
        let mut out = [0u8; 1];
        let status = unsafe {
            twr_unpack_body(
                [0u8].as_ptr(),
                0,
                rates.as_ptr(),
                cursors.as_ptr(),
                2,
                1,
                0,
                out.as_mut_ptr(),
                0,
            )
        };
        assert_eq!(status, OK);
        let status = unsafe {
            twr_pack_body_u8([0u8].as_ptr(), rates.as_ptr(), 2, 1, 0, out.as_mut_ptr(), 0)
        };
        assert_eq!(status, OK);
        let table = [0u8; 16];
        let status = unsafe {
            twr_window_codes_u8(
                [0u8].as_ptr(),
                0,
                rates.as_ptr(),
                2,
                std::ptr::null(),
                4,
                table.as_ptr(),
                16,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(status, OK);
    }
}
