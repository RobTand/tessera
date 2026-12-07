//! `decode._replay_window_codes`: replay every column's window states and gather their codes.
//!
//! `state_t = ((state_{t-1} << R) | bits_t) mod 2^L` from `state_{-1}` (the shard's start
//! state, else 0), and `code_t = table[state_t]`. A state depends only on the last
//! `ceil(L / R)` positions of its column (`decode.replay_window`'s closed form), so a band of
//! rows starts from a warm-up of at most that many rows, and the bands run in parallel.
#![forbid(unsafe_code)]

use rayon::prelude::*;

/// Rows each parallel task replays.
const BAND: usize = 256;
/// The widest window the engine replays: its table is `2^L` codes.
pub const MAX_WINDOW_BITS: u32 = 24;

/// Why the engine refused its input: the bridge filters its domain first.
#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    Shape,
    /// A rate outside `1..=L`, or `L` outside `1..=MAX_WINDOW_BITS`: the reference raises.
    Domain,
}

/// The codes of `bits` (`rows x rates.len()`, row-major) into `out` (the same shape).
/// `start[c]` is column `c`'s `state_{-1}`, two's complement as `decode.replay_window` reads it.
pub fn window_codes<T: Copy + Send + Sync>(
    bits: &[u8],
    rates: &[u8],
    start: Option<&[i64]>,
    window_bits: u32,
    table: &[T],
    out: &mut [T],
) -> Result<(), Refusal> {
    let cols = rates.len();
    if !(1..=MAX_WINDOW_BITS).contains(&window_bits)
        || rates
            .iter()
            .any(|&rate| rate == 0 || u32::from(rate) > window_bits)
    {
        return Err(Refusal::Domain);
    }
    if bits.len() != out.len()
        || table.len() != 1usize << window_bits
        || start.is_some_and(|start| start.len() != cols)
        || (cols == 0 && !bits.is_empty())
        || (cols > 0 && bits.len() % cols != 0)
    {
        return Err(Refusal::Shape);
    }
    if cols == 0 {
        return Ok(());
    }
    let mask = (1u32 << window_bits) - 1;
    let taps: Vec<usize> = rates
        .iter()
        .map(|&rate| window_bits.div_ceil(u32::from(rate)) as usize)
        .collect();
    let at = |r: usize, c: usize| bits.get(r * cols + c).copied().map_or(0, u32::from);
    out.par_chunks_mut(BAND * cols)
        .enumerate()
        .for_each(|(band, chunk)| {
            let first = band * BAND;
            let mut state: Vec<u32> = (0..cols)
                .map(|c| {
                    let rate = rates.get(c).copied().map_or(0, u32::from);
                    let reach = taps.get(c).copied().unwrap_or(0);
                    // A bit from row `first - j` is still in the window at `first` only
                    // when `j * R < L`, so `reach - 1` rows of warm-up rebuild the state
                    // from zero. Before row `reach - 1` the start state is still live.
                    let (from, mut s) = if first < reach {
                        let init = start.and_then(|s| s.get(c)).copied().unwrap_or(0);
                        (0, (init as u64 & u64::from(mask)) as u32)
                    } else {
                        (first + 1 - reach, 0)
                    };
                    for r in from..first {
                        s = ((s << rate) | at(r, c)) & mask;
                    }
                    s
                })
                .collect();
            for (r, row) in chunk.chunks_mut(cols).enumerate() {
                let base = (first + r) * cols;
                let lanes = row.iter_mut().zip(state.iter_mut()).zip(rates);
                for (c, ((slot, s), &rate)) in lanes.enumerate() {
                    let b = bits.get(base + c).copied().map_or(0, u32::from);
                    *s = ((*s << rate) | b) & mask;
                    if let Some(&code) = table.get(*s as usize) {
                        *slot = code;
                    }
                }
            }
        });
    Ok(())
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;

    /// The reference: `decode.replay_window`'s closed form, one tap at a time.
    fn closed_form(
        bits: &[u8],
        rates: &[u8],
        start: Option<&[i64]>,
        l: u32,
        table: &[i32],
    ) -> Vec<i32> {
        let cols = rates.len();
        let rows = bits.len() / cols;
        let mut out = vec![0; bits.len()];
        for c in 0..cols {
            let rate = u32::from(rates[c]);
            let taps = l.div_ceil(rate) as usize;
            for t in 0..rows {
                let mut s: i64 = 0;
                for j in 0..taps.min(t + 1) {
                    s |= i64::from(bits[(t - j) * cols + c]) << (j as u32 * rate);
                }
                if let Some(start) = start {
                    if t < taps {
                        s |= start[c] << ((t as u32 + 1) * rate);
                    }
                }
                out[t * cols + c] = table[(s & ((1 << l) - 1)) as usize];
            }
        }
        out
    }

    #[test]
    fn matches_the_closed_form_across_bands_rates_and_starts() {
        let mut seed = 0xDEAD_BEEF_CAFE_F00Du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (l, rows, cols) in [
            (8, 1, 3),
            (12, 300, 17),
            (3, 513, 5),
            (14, 257, 9),
            (1, 40, 2),
        ] {
            let rates: Vec<u8> = (0..cols)
                .map(|_| (next() % u64::from(l) + 1) as u8)
                .collect();
            let bits: Vec<u8> = (0..rows * cols)
                .map(|i| (next() & ((1 << rates[i % cols]) - 1)) as u8)
                .collect();
            let table: Vec<i32> = (0..1 << l).map(|_| (next() % 4096) as i32).collect();
            let start: Vec<i64> = (0..cols).map(|_| (next() % (1 << l)) as i64).collect();
            for start in [None, Some(&start[..])] {
                let mut out = vec![-1; rows * cols];
                assert_eq!(
                    window_codes(&bits, &rates, start, l, &table, &mut out),
                    Ok(())
                );
                assert_eq!(
                    out,
                    closed_form(&bits, &rates, start, l, &table),
                    "l {l} rows {rows}"
                );
            }
        }
    }

    #[test]
    fn a_negative_start_and_overwide_bits_replay_like_the_reference() {
        let (rates, l) = ([3u8, 5], 8);
        let bits: Vec<u8> = (0..600).map(|i| (i * 37 % 256) as u8).collect();
        let table: Vec<i32> = (0..256).collect();
        let start = [-3i64, i64::MIN + 5];
        let mut out = vec![0; 600];
        assert_eq!(
            window_codes(&bits, &rates, Some(&start), l, &table, &mut out),
            Ok(())
        );
        assert_eq!(out, closed_form(&bits, &rates, Some(&start), l, &table));
    }

    #[test]
    fn refuses_outside_the_domain_and_bad_shapes() {
        let table = [0u8; 256];
        let mut out = [0u8; 4];
        assert_eq!(
            window_codes(&[0; 4], &[0, 1], None, 8, &table, &mut out),
            Err(Refusal::Domain)
        );
        assert_eq!(
            window_codes(&[0; 4], &[9, 1], None, 8, &table, &mut out),
            Err(Refusal::Domain)
        );
        assert_eq!(
            window_codes(&[0; 4], &[1, 1], None, 0, &table, &mut out),
            Err(Refusal::Domain)
        );
        assert_eq!(
            window_codes(&[0; 4], &[1, 1], None, 7, &table, &mut out),
            Err(Refusal::Shape)
        );
        assert_eq!(
            window_codes(&[0; 3], &[1, 1], None, 8, &table, &mut out),
            Err(Refusal::Shape)
        );
        assert_eq!(
            window_codes(&[0; 4], &[1, 1], Some(&[0]), 8, &table, &mut out),
            Err(Refusal::Shape)
        );
        assert_eq!(
            window_codes(&[0; 4], &[1, 1], None, 8, &table, &mut out),
            Ok(())
        );
    }
}
