//! The C ABI that `src/tessera/_alphabet_rs.py` loads with `ctypes`.
//!
//! Every entry point returns [`OK`] after it fills its output, [`REFUSED`] when
//! the engine cannot reproduce the Python reference for these inputs (the
//! caller then runs the reference), or [`PANICKED`], which is a defect. No
//! panic unwinds across this boundary.

pub mod engine;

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

/// # Safety
/// `ptr` is null only when `len` is 0, and otherwise addresses `len` live `T`s.
unsafe fn input<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    match len {
        0 => Some(&[]),
        _ if ptr.is_null() || !ptr.is_aligned() => None,
        // SAFETY: the caller's contract above.
        _ => Some(unsafe { std::slice::from_raw_parts(ptr, len) }),
    }
}

/// # Safety
/// As [`input`], for `len` writable `T`s that nothing else aliases.
unsafe fn output<'a, T>(ptr: *mut T, len: usize) -> Option<&'a mut [T]> {
    match len {
        0 => Some(&mut []),
        _ if ptr.is_null() || !ptr.is_aligned() => None,
        // SAFETY: the caller's contract above.
        _ => Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) }),
    }
}

fn codes(raw: &[u32]) -> Vec<usize> {
    raw.iter().map(|&c| c as usize).collect()
}

fn fill_blocks(out: &mut [u32], blocks: &[Vec<usize>]) -> Option<()> {
    let flat: Vec<u32> = blocks.iter().flatten().map(|&c| u32::try_from(c).ok()).collect::<Option<_>>()?;
    (flat.len() == out.len()).then(|| out.copy_from_slice(&flat))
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
        let out = unsafe { output(out, count) }?;
        out.copy_from_slice(&engine::gaussian_source(count, sigma));
        Some(())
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
        let out = unsafe { output(out, count) }?;
        let out_len = unsafe { output(out_len, 1) }?;
        let source = engine::group_scaled_source(peak, group, count)?;
        out.get_mut(..source.len())?.copy_from_slice(&source);
        out_len[0] = source.len();
        Some(())
    })
}

/// `_lloyd_levels(source, size, iterations)` into `out[size]`.
///
/// # Safety
/// `source` addresses `n` doubles and `out` `size` writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tas_lloyd_levels(source: *const f64, n: usize, size: usize, iterations: usize, out: *mut f64) -> i32 {
    guard(|| {
        let source = unsafe { input(source, n) }?;
        let out = unsafe { output(out, size) }?;
        out.copy_from_slice(&engine::lloyd_levels(source, size, iterations)?);
        Some(())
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
        let values = unsafe { input(values, size) }?;
        let order = codes(unsafe { input(order, size) }?);
        let samples = unsafe { input(samples, n) }?;
        let out = unsafe { output(out, size) }?;
        fill_blocks(out, &engine::scalar_blocks(values, &order, samples, anchors, width, depth)?)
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
        let values = unsafe { input(values, len) }?;
        let keys = codes(unsafe { input(keys, len) }?);
        let out = unsafe { output(out, size) }?;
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
        let prefix = unsafe { input(prefix, prefix_len) }?;
        let values = unsafe { input(values, n_values) }?;
        let native = if has_native == 0 { None } else { Some(unsafe { input(native, n_native) }?) };
        let keys = unsafe { input(keys, n_keys) }?;
        let out = unsafe { output(out, 64) }?;
        out.copy_from_slice(&engine::grid_digest(prefix, values, native, keys));
        Some(())
    })
}
