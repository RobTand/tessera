//! The C ABI that `src/tessera/_alphabet_rs.py` loads with `ctypes`.
//!
//! Every entry point returns [`OK`] after it fills its output, [`REFUSED`] when
//! the engine cannot reproduce the Python reference for these inputs (the
//! caller then runs the reference), or [`PANICKED`], which is a defect. No
//! panic unwinds across this boundary.

pub mod engine;

use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Bumped whenever a signature below changes.
pub const ABI_VERSION: u32 = 1;
pub const OK: i32 = 0;
pub const REFUSED: i32 = 1;
pub const PANICKED: i32 = 2;

fn guard(body: impl FnOnce() -> Option<()>) -> i32 {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Some(())) => OK,
        Ok(None) => REFUSED,
        Err(_) => PANICKED,
    }
}

/// The byte range of one buffer handed across the ABI. An empty buffer has none.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Span {
    start: usize,
    end: usize,
}

impl Span {
    fn overlaps(self, other: Span) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// The span of `len` `T`s at `ptr`, or `None` when no slice may start there:
/// a null or misaligned pointer, a byte length past `isize::MAX`, or an end
/// address that wraps. Every product and sum is checked, never saturated.
fn span<T>(ptr: *const T, len: usize) -> Option<Span> {
    if len == 0 {
        return Some(Span { start: 0, end: 0 });
    }
    if ptr.is_null() || ptr.align_offset(align_of::<T>()) != 0 {
        return None;
    }
    let bytes = len.checked_mul(size_of::<T>())?;
    if bytes > isize::MAX as usize {
        return None;
    }
    let start = ptr.addr();
    Some(Span {
        start,
        end: start.checked_add(bytes)?,
    })
}

/// `Some` when every output is disjoint from every input and every other output.
fn exclusive(outputs: &[Span], inputs: &[Span]) -> Option<()> {
    let clash = outputs.iter().enumerate().any(|(i, out)| {
        inputs
            .iter()
            .chain(&outputs[i + 1..])
            .any(|other| out.overlaps(*other))
    });
    (!clash).then_some(())
}

/// # Safety
/// [`span`] accepted `(ptr, len)`, and the memory is live for `'a`.
unsafe fn read<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// # Safety
/// As [`read`], and [`exclusive`] accepted the span: nothing else aliases it.
/// The memory may be uninitialized, so the slice is of `MaybeUninit<T>` and is only written.
unsafe fn write<'a, T>(ptr: *mut T, len: usize) -> &'a mut [MaybeUninit<T>] {
    if len == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<T>>(), len) }
    }
}

/// Write `src` into `out`, which must be exactly as long.
fn fill<T: Copy>(out: &mut [MaybeUninit<T>], src: &[T]) -> Option<()> {
    (out.len() == src.len()).then(|| {
        out.iter_mut().zip(src).for_each(|(slot, &value)| {
            slot.write(value);
        })
    })
}

fn codes(raw: &[u32]) -> Vec<usize> {
    raw.iter().map(|&c| c as usize).collect()
}

fn fill_blocks(out: &mut [MaybeUninit<u32>], blocks: &[Vec<usize>]) -> Option<()> {
    let flat: Vec<u32> = blocks
        .iter()
        .flatten()
        .map(|&c| u32::try_from(c).ok())
        .collect::<Option<_>>()?;
    fill(out, &flat)
}

#[unsafe(no_mangle)]
pub extern "C" fn tas_abi_version() -> u32 {
    ABI_VERSION
}

/// `GAUSSIAN_SOURCE(count, sigma)` into `out[count]`.
///
/// # Safety
/// `out` addresses `count` writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tas_gaussian_source(count: usize, sigma: f64, out: *mut f64) -> i32 {
    guard(|| {
        exclusive(&[span(out, count)?], &[])?;
        let out = unsafe { write(out, count) };
        fill(out, &engine::gaussian_source(count, sigma))
    })
}

/// `GROUP_SCALED_SOURCE(peak, group, count)` into `out[count]`; its length into `out_len`.
///
/// # Safety
/// `out` addresses `count` writable doubles and `out_len` one writable `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tas_group_scaled_source(
    peak: f64,
    group: usize,
    count: usize,
    out: *mut f64,
    out_len: *mut usize,
) -> i32 {
    guard(|| {
        exclusive(&[span(out, count)?, span(out_len, 1)?], &[])?;
        let (out, out_len) = unsafe { (write(out, count), write(out_len, 1)) };
        let source = engine::group_scaled_source(peak, group, count)?;
        fill(out.get_mut(..source.len())?, &source)?;
        fill(out_len, &[source.len()])
    })
}

/// `_lloyd_levels(source, size, iterations)` into `out[size]`.
///
/// # Safety
/// `source` addresses `n` doubles and `out` `size` writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tas_lloyd_levels(
    source: *const f64,
    n: usize,
    size: usize,
    iterations: usize,
    out: *mut f64,
) -> i32 {
    guard(|| {
        exclusive(&[span(out, size)?], &[span(source, n)?])?;
        let (source, out) = unsafe { (read(source, n), write(out, size)) };
        fill(out, &engine::lloyd_levels(source, size, iterations)?)
    })
}

/// The scalar `build_forest` blocks, flat in anchor then completion order, into `out[size]`.
///
/// # Safety
/// `values` and `order` address `size` elements, `samples` `n`, and `out` `size` writable codes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tas_scalar_blocks(
    values: *const f64,
    order: *const u32,
    size: usize,
    samples: *const f64,
    n: usize,
    anchors: usize,
    width: usize,
    depth: u32,
    out: *mut u32,
) -> i32 {
    guard(|| {
        exclusive(
            &[span(out, size)?],
            &[span(values, size)?, span(order, size)?, span(samples, n)?],
        )?;
        let (values, order, samples) = unsafe {
            (
                read(values, size),
                codes(read(order, size)),
                read(samples, n),
            )
        };
        let out = unsafe { write(out, size) };
        fill_blocks(
            out,
            &engine::scalar_blocks(values, &order, samples, anchors, width, depth)?,
        )
    })
}

/// The k-tuple `build_forest` blocks of a `size`-code, arity-`arity` grid into `out[size]`.
///
/// # Safety
/// `values` and `keys` address `size * arity` elements and `out` `size` writable codes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tas_kd_blocks(
    values: *const f64,
    keys: *const u32,
    size: usize,
    arity: usize,
    anchors: usize,
    width: usize,
    depth: u32,
    out: *mut u32,
) -> i32 {
    guard(|| {
        let len = size.checked_mul(arity)?;
        exclusive(&[span(out, size)?], &[span(values, len)?, span(keys, len)?])?;
        let (values, keys) = unsafe { (read(values, len), codes(read(keys, len))) };
        let out = unsafe { write(out, size) };
        let grid = engine::KdGrid::new(values, &keys, arity)?;
        fill_blocks(out, &grid.blocks(anchors, width, depth)?)
    })
}

/// `grid_digest`'s lowercase hex into `out[64]`. `has_native` is 0 for `native=None`.
///
/// # Safety
/// Each pointer addresses its length in elements; `out` addresses 64 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tas_grid_digest(
    prefix: *const u8,
    prefix_len: usize,
    values: *const f64,
    n_values: usize,
    has_native: i32,
    native: *const u32,
    n_native: usize,
    keys: *const u32,
    n_keys: usize,
    out: *mut u8,
) -> i32 {
    guard(|| {
        let native_len = if has_native == 0 { 0 } else { n_native };
        let inputs = [
            span(prefix, prefix_len)?,
            span(values, n_values)?,
            span(native, native_len)?,
            span(keys, n_keys)?,
        ];
        exclusive(&[span(out, 64)?], &inputs)?;
        let (prefix, values, keys) = unsafe {
            (
                read(prefix, prefix_len),
                read(values, n_values),
                read(keys, n_keys),
            )
        };
        let native = (has_native != 0).then(|| unsafe { read(native, n_native) });
        let out = unsafe { write(out, 64) };
        fill(out, &engine::grid_digest(prefix, values, native, keys))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_refuses_what_no_slice_may_start_at() {
        let words = [0u64; 4];
        let base = words.as_ptr();
        assert_eq!(
            span(std::ptr::null::<u64>(), 0),
            Some(Span { start: 0, end: 0 })
        );
        assert_eq!(span(std::ptr::null::<u64>(), 1), None);
        assert_eq!(
            span(base.cast::<u8>().wrapping_add(1).cast::<u64>(), 1),
            None
        );
        assert_eq!(span(base, usize::MAX / 4), None);
        assert_eq!(span(base, (isize::MAX as usize) / 8 + 1), None);
        assert_eq!(span(base, 4).map(|s| s.end - s.start), Some(32));
    }

    #[test]
    fn outputs_must_not_alias() {
        let at = |start, end| Span { start, end };
        assert_eq!(exclusive(&[at(0, 8)], &[at(8, 16)]), Some(()));
        assert_eq!(exclusive(&[at(0, 8)], &[at(7, 16)]), None);
        assert_eq!(exclusive(&[at(0, 8), at(4, 12)], &[]), None);
        assert_eq!(exclusive(&[at(0, 0)], &[at(0, 8)]), Some(()));
    }

    #[test]
    fn an_aliased_output_is_refused_at_the_abi() {
        let mut buffer = [0.0f64; 8];
        let ptr = buffer.as_mut_ptr();
        assert_eq!(
            unsafe { tas_lloyd_levels(ptr, 8, 4, 10, ptr.wrapping_add(4)) },
            REFUSED
        );
        assert_eq!(
            unsafe { tas_gaussian_source(4, 1.0, std::ptr::null_mut()) },
            REFUSED
        );
    }
}
