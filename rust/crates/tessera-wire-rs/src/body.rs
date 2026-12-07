//! `wire.unpack_body`'s CPU expansion and `wire.pack_body`'s CPU packing of the BODY plane.
//!
//! The plane is column-major: column `c` is `rows / span` super-symbols of
//! `field_widths(rates[c], span)` bits, most significant first, from its bit cursor. The
//! unpacked plane is `rows x cols`, row-major.
#![forbid(unsafe_code)]

use crate::pool;

/// Rows each parallel unpacking task expands.
const BAND: usize = 64;
/// Columns a task advances together, row by row: their stream words stay in L1 while
/// each output row segment is written contiguously.
const TILE: usize = 256;
/// Columns per parallel packing task.
const COLUMNS_PER_TASK: usize = 64;

/// Why the engine refused its input. The bridge filters its domain first, so any of these
/// is a bridge defect, reported as `BAD_ARGUMENT`.
#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    Shape,
    Width,
    Overrun,
    /// A value does not fit its field: the Python reference raises the message.
    Range,
}

/// The field width of every position of one super-symbol: `rate`, then `rate + 1`
/// (`wire.field_widths`).
fn width(rate: u8, position: usize) -> u32 {
    u32::from(rate) + u32::from(position > 0)
}

/// The 64 bits from byte `at >> 3` of `plane`, big-endian, shifted so bit `at` is the top
/// bit. Bytes past the end read as zero; [`unpack`] has proved no field reaches them.
fn window(plane: &[u8], at: u64) -> u64 {
    let byte = usize::try_from(at >> 3).unwrap_or(usize::MAX);
    let word = match plane.get(byte..byte.saturating_add(8)) {
        Some(&[a, b, c, d, e, f, g, h]) => u64::from_be_bytes([a, b, c, d, e, f, g, h]),
        _ => {
            let mut tail = [0u8; 8];
            let rest = plane.get(byte..).unwrap_or_default();
            tail.iter_mut().zip(rest).for_each(|(t, &b)| *t = b);
            u64::from_be_bytes(tail)
        }
    };
    word << (at & 7)
}

/// `width` (1..=8) bits read most-significant first from bit `at` of `plane`.
fn field(plane: &[u8], at: u64, width: u32) -> u8 {
    (window(plane, at) >> (64 - width)) as u8
}

/// Expand `plane` into `out` (`rows x rates.len()`, row-major): column `c` holds
/// `rows / span` super-symbols of `field_widths(rates[c], span)` bits from bit
/// `cursors[c]`. A zero-rate column is all zeros.
///
/// Refuses a `rows` that is not a whole number of super-symbols, a field wider than a
/// byte, and a column whose last field ends past the plane.
pub fn unpack(
    plane: &[u8],
    rates: &[u8],
    cursors: &[u64],
    span: usize,
    rows: usize,
    out: &mut [u8],
) -> Result<(), Refusal> {
    let cols = rates.len();
    if span == 0
        || rows % span != 0
        || cursors.len() != cols
        || rows.checked_mul(cols) != Some(out.len())
    {
        return Err(Refusal::Shape);
    }
    let symbols = u64::try_from(rows / span).map_err(|_| Refusal::Shape)?;
    let plane_bits = u64::try_from(plane.len())
        .ok()
        .and_then(|len| len.checked_mul(8))
        .ok_or(Refusal::Shape)?;
    for (&rate, &cursor) in rates.iter().zip(cursors) {
        if rate == 0 {
            continue;
        }
        if width(rate, span - 1) > 8 {
            return Err(Refusal::Width);
        }
        let per = (0..span).map(|p| u64::from(width(rate, p))).sum::<u64>();
        let end = per
            .checked_mul(symbols)
            .and_then(|bits| bits.checked_add(cursor));
        if end.is_none_or(|end| end > plane_bits) {
            return Err(Refusal::Overrun);
        }
    }
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    // A band holds a whole number of super-symbols, so each starts at position 0.
    let band_rows = BAND.div_ceil(span) * span;
    let band_len = band_rows.checked_mul(cols).ok_or(Refusal::Shape)?;
    let per: Vec<u64> = rates
        .iter()
        .map(|&rate| {
            (0..span).map(|p| u64::from(width(rate, p))).sum::<u64>() * u64::from(rate > 0)
        })
        .collect();
    pool::for_each_chunk(out, band_len, |band, chunk| {
        // The band's first super-symbol; `per * symbol + cursor` is below the column's
        // checked end above.
        let symbol = ((band * band_rows) / span) as u64;
        let mut at: Vec<u64> = cursors
            .iter()
            .zip(&per)
            .map(|(&c, &p)| c + p * symbol)
            .collect();
        for tile in (0..cols).step_by(TILE) {
            let end = (tile + TILE).min(cols);
            let (rates, at) = (
                rates.get(tile..end).unwrap_or_default(),
                at.get_mut(tile..end).unwrap_or_default(),
            );
            for (r, row) in chunk.chunks_mut(cols).enumerate() {
                let label = u32::from(r % span > 0);
                let lanes = row
                    .get_mut(tile..end)
                    .unwrap_or_default()
                    .iter_mut()
                    .zip(rates)
                    .zip(at.iter_mut());
                for ((slot, &rate), at) in lanes {
                    let w = (u32::from(rate) + label) * u32::from(rate > 0);
                    *slot = if w == 0 { 0 } else { field(plane, *at, w) };
                    *at += u64::from(w);
                }
            }
        }
    });
    Ok(())
}

/// A plane element that may not fit its field.
pub trait Element: Copy + Sync {
    fn bits(self) -> Option<u64>;
}

impl Element for u8 {
    fn bits(self) -> Option<u64> {
        Some(u64::from(self))
    }
}

impl Element for i64 {
    fn bits(self) -> Option<u64> {
        u64::try_from(self).ok()
    }
}

/// OR `value` (`width` bits, at most 32) into `out` at bit `at`, most significant first.
/// `out` has 8 bytes of slack past the last field.
fn or_field(out: &mut [u8], at: u64, value: u64, width: u32) {
    let byte = usize::try_from(at >> 3).unwrap_or(usize::MAX);
    if let Some(dest) = out.get_mut(byte..byte.saturating_add(8)) {
        let bits = (value << (64 - width)) >> (at & 7);
        for (slot, b) in dest.iter_mut().zip(bits.to_be_bytes()) {
            *slot |= b;
        }
    }
}

/// Pack `values` (`rows x rates.len()`, row-major) into `plane`: the bytes `wire.pack_body`
/// writes, trailing pad bits zero. `plane` must be exactly the plane's length. Refuses a
/// value that does not fit its field with [`Refusal::Range`], and a field wider than 32 bits
/// with [`Refusal::Width`]; `plane` is then unspecified.
pub fn pack<T: Element>(
    values: &[T],
    rates: &[u8],
    span: usize,
    rows: usize,
    plane: &mut [u8],
) -> Result<(), Refusal> {
    let cols = rates.len();
    if span == 0 || rows % span != 0 || rows.checked_mul(cols) != Some(values.len()) {
        return Err(Refusal::Shape);
    }
    if rates.iter().any(|&rate| width(rate, span - 1) > 32) {
        return Err(Refusal::Width);
    }
    if rows == 0 || cols == 0 {
        // No field: the plane is empty, and no per-column offset is allocated.
        return if plane.is_empty() {
            Ok(())
        } else {
            Err(Refusal::Shape)
        };
    }
    // `wire._columns_from_packed`'s size: `(span * rate + span - 1) * (rows / span)`,
    // every product and sum checked.
    let (span64, symbols) = (span as u64, (rows / span) as u64);
    let column_bits = |rate: u8| -> Option<u64> {
        let per = span64
            .checked_mul(u64::from(rate))?
            .checked_add(span64 - 1)?;
        per.checked_mul(symbols)
            .map(|bits| bits * u64::from(rate > 0))
    };
    let mut starts = Vec::with_capacity(cols);
    let mut total = 0u64;
    for &rate in rates {
        starts.push(total);
        total = column_bits(rate)
            .and_then(|bits| total.checked_add(bits))
            .ok_or(Refusal::Shape)?;
    }
    if u64::try_from(plane.len()).ok() != Some(total.div_ceil(8)) {
        return Err(Refusal::Shape);
    }
    let tasks: Vec<Result<(usize, Vec<u8>), Refusal>> =
        pool::map(cols.div_ceil(COLUMNS_PER_TASK), |task| {
            let first = task * COLUMNS_PER_TASK;
            let last = (first + COLUMNS_PER_TASK).min(cols);
            let start = starts.get(first).copied().unwrap_or(0);
            let stop = starts.get(last).copied().unwrap_or(total);
            // The task's bytes start on the byte holding `start`; 8 bytes of slack let every
            // field be written as one 64-bit OR.
            let base = start & !7;
            let mut out = vec![0u8; usize::try_from((stop - base).div_ceil(8)).unwrap_or(0) + 8];
            let rates = rates.get(first..last).unwrap_or_default();
            let mut at: Vec<u64> = starts
                .get(first..last)
                .unwrap_or_default()
                .iter()
                .map(|&s| s - base)
                .collect();
            for r in 0..rows {
                let label = u32::from(r % span > 0);
                let row = values
                    .get(r * cols + first..r * cols + last)
                    .unwrap_or_default();
                for ((&value, &rate), at) in row.iter().zip(rates).zip(at.iter_mut()) {
                    let w = (u32::from(rate) + label) * u32::from(rate > 0);
                    let value = value
                        .bits()
                        .filter(|&v| v >> w == 0)
                        .ok_or(Refusal::Range)?;
                    if w > 0 {
                        or_field(&mut out, *at, value, w);
                        *at += u64::from(w);
                    }
                }
            }
            out.truncate(usize::try_from((stop - base).div_ceil(8)).unwrap_or(0));
            usize::try_from(base >> 3)
                .map(|byte| (byte, out))
                .map_err(|_| Refusal::Shape)
        });
    let tasks = tasks.into_iter().collect::<Result<Vec<_>, Refusal>>()?;
    plane.fill(0);
    for (byte, chunk) in tasks {
        let dest = plane.get_mut(byte..).unwrap_or_default();
        // Chunks hold disjoint bit ranges, so a byte two chunks share is their OR.
        for (slot, bits) in dest.iter_mut().zip(chunk) {
            *slot |= bits;
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;

    /// The reference: one bit at a time, column by column.
    fn slow(plane: &[u8], rates: &[u8], cursors: &[u64], span: usize, rows: usize) -> Vec<u8> {
        let cols = rates.len();
        let mut out = vec![0u8; rows * cols];
        let bit = |i: u64| (plane[(i >> 3) as usize] >> (7 - (i & 7))) & 1;
        for c in 0..cols {
            let mut at = cursors[c];
            for r in 0..rows {
                if rates[c] == 0 {
                    break;
                }
                let mut v = 0u8;
                for _ in 0..width(rates[c], r % span) {
                    v = (v << 1) | bit(at);
                    at += 1;
                }
                out[r * cols + c] = v;
            }
        }
        out
    }

    fn layout(rates: &[u8], span: usize, rows: usize) -> (Vec<u64>, u64) {
        let mut cursor = 0u64;
        let cursors = rates
            .iter()
            .map(|&rate| {
                let start = cursor;
                if rate > 0 {
                    let per: u64 = (0..span).map(|p| u64::from(width(rate, p))).sum();
                    cursor += per * (rows / span) as u64;
                }
                start
            })
            .collect();
        (cursors, cursor)
    }

    #[test]
    fn matches_the_bit_reference_on_mixed_rates_and_spans() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (span, rows) in [(1, 1), (1, 7), (1, 130), (2, 6), (3, 201), (4, 64)] {
            let max_rate = if span == 1 { 8 } else { 7 };
            let rates: Vec<u8> = (0..37).map(|_| (next() % (max_rate + 1)) as u8).collect();
            let (cursors, bits) = layout(&rates, span, rows);
            let plane: Vec<u8> = (0..bits.div_ceil(8)).map(|_| next() as u8).collect();
            let mut out = vec![0xAAu8; rows * rates.len()];
            assert_eq!(
                unpack(&plane, &rates, &cursors, span, rows, &mut out),
                Ok(())
            );
            assert_eq!(
                out,
                slow(&plane, &rates, &cursors, span, rows),
                "span {span} rows {rows}"
            );
        }
    }

    #[test]
    fn pack_is_the_inverse_of_unpack_and_refuses_out_of_range() {
        let mut seed = 0x0123_4567_89AB_CDEFu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (span, rows, cols) in [
            (1, 1, 1),
            (1, 9, 130),
            (2, 6, 71),
            (3, 201, 37),
            (1, 64, 200),
        ] {
            let max_rate = if span == 1 { 8 } else { 7 };
            let rates: Vec<u8> = (0..cols).map(|_| (next() % (max_rate + 1)) as u8).collect();
            let mut values = vec![0u8; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let w = if rates[c] == 0 {
                        0
                    } else {
                        width(rates[c], r % span)
                    };
                    values[r * cols + c] = (next() & ((1u64 << w) - 1)) as u8;
                }
            }
            let (cursors, bits) = layout(&rates, span, rows);
            let mut plane = vec![0xFFu8; bits.div_ceil(8) as usize];
            assert_eq!(pack(&values, &rates, span, rows, &mut plane), Ok(()));
            let wide: Vec<i64> = values.iter().map(|&v| i64::from(v)).collect();
            let mut again = vec![0x5Au8; plane.len()];
            assert_eq!(pack(&wide, &rates, span, rows, &mut again), Ok(()));
            assert_eq!(again, plane);
            let mut back = vec![0u8; rows * cols];
            assert_eq!(
                unpack(&plane, &rates, &cursors, span, rows, &mut back),
                Ok(())
            );
            assert_eq!(back, values, "span {span} rows {rows} cols {cols}");
        }
        let mut one = [0u8; 1];
        assert_eq!(pack(&[2u8], &[1], 1, 1, &mut one), Err(Refusal::Range));
        assert_eq!(pack(&[1u8], &[0], 1, 1, &mut []), Err(Refusal::Range));
        assert_eq!(pack(&[-1i64], &[4], 1, 1, &mut one), Err(Refusal::Range));
        assert_eq!(pack(&[0u8; 2], &[4], 1, 2, &mut []), Err(Refusal::Shape));
        // Span 2 at rate 4: widths 4 and 5, nine bits, two bytes.
        assert_eq!(pack(&[0xFu8, 0x1F], &[4], 2, 2, &mut [0; 2]), Ok(()));
    }

    #[test]
    fn zero_rows_need_an_empty_plane_and_no_offsets() {
        assert_eq!(pack::<u8>(&[], &[4; 3], 1, 0, &mut []), Ok(()));
        assert_eq!(
            pack::<u8>(&[], &[4; 3], 1, 0, &mut [0]),
            Err(Refusal::Shape)
        );
        assert_eq!(pack::<u8>(&[], &[], 1, 5, &mut []), Ok(()));
    }

    #[test]
    fn refuses_shape_width_and_overrun() {
        let mut out = vec![0u8; 4];
        assert_eq!(
            unpack(&[0; 4], &[1, 1], &[0, 2], 2, 3, &mut out),
            Err(Refusal::Shape)
        );
        assert_eq!(
            unpack(&[0; 4], &[1, 1], &[0], 1, 2, &mut out),
            Err(Refusal::Shape)
        );
        assert_eq!(
            unpack(&[0; 4], &[8, 1], &[0, 2], 2, 2, &mut out),
            Err(Refusal::Width)
        );
        assert_eq!(
            unpack(&[0; 1], &[4, 1], &[0, 8], 1, 2, &mut out),
            Err(Refusal::Overrun)
        );
        assert_eq!(unpack(&[0; 2], &[4, 4], &[0, 8], 1, 2, &mut out), Ok(()));
        assert_eq!(
            unpack(&[0; 2], &[4], &[u64::MAX], 1, 4, &mut out),
            Err(Refusal::Overrun)
        );
    }
}
