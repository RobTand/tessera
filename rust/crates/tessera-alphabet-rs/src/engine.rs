//! The Stage-C engine of `src/tessera/alphabet.py`, operation for operation.
//!
//! Every function here returns what the Python reference returns, bit for
//! bit, or `None`. Bit parity needs three things that are easy to lose:
//!
//! * CPython's own arithmetic. `sum()` over floats is Neumaier-compensated
//!   since 3.12 ([`PySum`]); `x ** 2` is libm `pow` behind CPython's special
//!   cases ([`py_sq`]); `math.erf` and `math.exp` are libm. The libm calls go
//!   to the same shared library the interpreter uses, and the exponent of
//!   `pow` is opaque so LLVM cannot rewrite `pow(x, 2.0)` as `x * x`.
//! * Python's orders. Sorts are stable on a `<`-only comparison
//!   ([`lt_order`]), `min` and `max` keep the first extremum, and
//!   `bisect.bisect` is `bisect_right`.
//! * Refusal instead of guessing. A non-finite input, or an intermediate where
//!   CPython raises (a `pow` overflow or underflow), returns `None`, and the
//!   Python reference runs instead and raises or returns as it always did.

use std::cmp::Ordering;
use std::hint::black_box;

use sha2::{Digest, Sha256};

unsafe extern "C" {
    safe fn erf(x: f64) -> f64;
    safe fn exp(x: f64) -> f64;
    safe fn pow(x: f64, y: f64) -> f64;
}

/// `sum()` over exact floats, as CPython >= 3.12 computes it.
#[derive(Default)]
struct PySum {
    total: f64,
    compensation: f64,
    started: bool,
}

impl PySum {
    fn add(&mut self, x: f64) {
        if !self.started {
            // `0 + x0`: the int start becomes the first float, uncompensated.
            self.total = 0.0 + x;
            self.started = true;
            return;
        }
        let t = self.total + x;
        if self.total.abs() >= x.abs() {
            self.compensation += (self.total - t) + x;
        } else {
            self.compensation += (x - t) + self.total;
        }
        self.total = t;
    }

    fn value(&self) -> f64 {
        if self.compensation != 0.0 && self.compensation.is_finite() {
            self.total + self.compensation
        } else {
            self.total
        }
    }
}

fn py_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = PySum::default();
    xs.into_iter().for_each(|x| sum.add(x));
    sum.value()
}

/// `py_sum` over fallible terms: the first refusal refuses the sum.
fn try_sum(xs: impl IntoIterator<Item = Option<f64>>) -> Option<f64> {
    let mut sum = PySum::default();
    for x in xs {
        sum.add(x?);
    }
    Some(sum.value())
}

/// `x ** 2` as CPython's `float_pow` computes it, or `None` where it raises.
///
/// `float_pow` raises on any libm range error, and glibc reports one for an
/// underflow as well as an overflow, so every result that is not a normal
/// float is refused rather than guessed.
fn py_sq(x: f64) -> Option<f64> {
    if x == 0.0 {
        return Some(0.0);
    }
    let magnitude = x.abs();
    if magnitude == 1.0 {
        return Some(1.0);
    }
    let square = pow(magnitude, black_box(2.0));
    square.is_normal().then_some(square)
}

/// Python's `<` as an order: the comparison every Python sort here makes.
fn lt_order(a: f64, b: f64) -> Ordering {
    if a < b {
        Ordering::Less
    } else if b < a {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// `bisect.bisect_right`, the same probe sequence as CPython's.
fn bisect_right(cuts: &[f64], x: f64) -> usize {
    let (mut lo, mut hi) = (0, cuts.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if x < cuts[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

fn midpoints(ladder: &[f64]) -> Vec<f64> {
    ladder
        .windows(2)
        .map(|pair| (pair[0] + pair[1]) / 2.0)
        .collect()
}

/// The first index whose key is strictly below every earlier one: `min()`.
fn first_min<T: Copy>(items: &[T], mut key: impl FnMut(T) -> Option<f64>) -> Option<T> {
    let mut best: Option<(T, f64)> = None;
    for &item in items {
        let cost = key(item)?;
        if best.is_none_or(|(_, held)| cost < held) {
            best = Some((item, cost));
        }
    }
    best.map(|(item, _)| item)
}

fn all_finite(xs: &[f64]) -> bool {
    xs.iter().all(|x| x.is_finite())
}

/// `GAUSSIAN_SOURCE(count, sigma)`.
pub fn gaussian_source(count: usize, sigma: f64) -> Vec<f64> {
    let root2 = 2f64.sqrt();
    let ppf = |p: f64| {
        let (mut lo, mut hi) = (-8.0f64, 8.0f64);
        for _ in 0..64 {
            let mid = (lo + hi) / 2.0;
            if 0.5 * (1.0 + erf(mid / root2)) < p {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (lo + hi) / 2.0
    };
    (0..count)
        .map(|index| sigma * ppf((index as f64 + 0.5) / count as f64))
        .collect()
}

/// `GROUP_SCALED_SOURCE(peak, group, count)`.
pub fn group_scaled_source(peak: f64, group: usize, count: usize) -> Option<Vec<f64>> {
    if group == 0 || !peak.is_finite() {
        return None;
    }
    let mut base = gaussian_source(count, 1.0);
    let mut state: u64 = 0x2545_F491;
    for index in (1..base.len()).rev() {
        state = (state * 1_103_515_245 + 12_345) & 0x7FFF_FFFF;
        base.swap(index, (state % (index as u64 + 1)) as usize);
    }
    let mut out = Vec::with_capacity(base.len());
    for chunk in base.chunks_exact(group) {
        let amax = chunk
            .iter()
            .fold(0.0f64, |held, value| held.max(value.abs()));
        if amax == 0.0 {
            continue;
        }
        out.extend(chunk.iter().map(|value| value * peak / amax));
    }
    out.sort_by(|a, b| lt_order(*a, *b));
    all_finite(&out).then_some(out)
}

/// `_lloyd_levels(source, size, iterations)`.
pub fn lloyd_levels(source: &[f64], size: usize, iterations: usize) -> Option<Vec<f64>> {
    let (&lo, &hi) = (source.first()?, source.last()?);
    if size < 2 || !all_finite(source) {
        return None;
    }
    let span = hi - lo;
    let mut levels: Vec<f64> = (0..size)
        .map(|index| lo + span * index as f64 / (size - 1) as f64)
        .collect();
    for _ in 0..iterations {
        if !all_finite(&levels) {
            return None;
        }
        let cuts = midpoints(&levels);
        let mut sums: Vec<PySum> = (0..size).map(|_| PySum::default()).collect();
        let mut counts = vec![0usize; size];
        for &sample in source {
            let bucket = bisect_right(&cuts, sample);
            sums[bucket].add(sample);
            counts[bucket] += 1;
        }
        let mut updated: Vec<f64> = (0..size)
            .map(|i| match counts[i] {
                0 => levels[i],
                n => sums[i].value() / n as f64,
            })
            .collect();
        if !all_finite(&updated) {
            return None;
        }
        updated.sort_by(|a, b| lt_order(*a, *b));
        if updated == levels {
            break;
        }
        levels = updated;
    }
    Some(levels)
}

/// The scalar forest of `build_forest` below the cap: both candidate
/// partitions built, routed, ordered and priced at `c = 0`, the cheaper kept.
pub fn scalar_blocks(
    values: &[f64],
    order: &[usize],
    samples: &[f64],
    anchors: usize,
    width: usize,
    depth: u32,
) -> Option<Vec<Vec<usize>>> {
    let size = values.len();
    let permutation = {
        let mut seen = vec![false; size];
        order.len() == size
            && order
                .iter()
                .all(|&c| c < size && !std::mem::replace(&mut seen[c], true))
    };
    if depth == 0
        || width != 1usize.checked_shl(depth)?
        || anchors.checked_mul(width)? != size
        || !permutation
        || samples.is_empty()
        || !all_finite(values)
        || !all_finite(samples)
    {
        return None;
    }
    let contiguous: Vec<Vec<usize>> = order.chunks_exact(width).map(<[usize]>::to_vec).collect();
    let (balanced, reps) = mass_balanced_blocks(values, samples, anchors, width)?;
    let mut best: Option<(f64, Vec<Vec<usize>>)> = None;
    for (blocks, seed) in [(contiguous, None), (balanced, Some(reps))] {
        let routed = partition_routing(values, samples, &blocks, seed)?;
        let ordered = blocks
            .iter()
            .zip(&routed)
            .map(|(block, assigned)| order_block(values, block, assigned, depth))
            .collect::<Option<Vec<_>>>()?;
        let cost = emitted_cost(values, samples, &ordered)?;
        if best.as_ref().is_none_or(|(held, _)| cost < *held) {
            best = Some((cost, ordered));
        }
    }
    best.map(|(_, blocks)| blocks)
}

/// `_mass_balanced_blocks`: blocks grouped by source mass, and their anchors.
fn mass_balanced_blocks(
    values: &[f64],
    samples: &[f64],
    anchors: usize,
    width: usize,
) -> Option<(Vec<Vec<usize>>, Vec<usize>)> {
    let size = values.len();
    let targets = lloyd_levels(samples, anchors, 1000)?;
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    pairs.try_reserve_exact(anchors.checked_mul(size)?).ok()?;
    for (t, target) in targets.iter().enumerate() {
        pairs.extend(
            values
                .iter()
                .enumerate()
                .map(|(c, value)| ((target - value).abs(), t, c)),
        );
    }
    pairs.sort_by(|a, b| lt_order(a.0, b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut rep_of: Vec<Option<usize>> = vec![None; anchors];
    let mut taken = vec![false; size];
    let mut placed = 0;
    for &(_, target, code) in &pairs {
        if rep_of[target].is_none() && !taken[code] {
            rep_of[target] = Some(code);
            taken[code] = true;
            placed += 1;
            if placed == anchors {
                break;
            }
        }
    }
    let reps: Vec<usize> = rep_of.into_iter().collect::<Option<_>>()?;
    let mut members: Vec<Vec<usize>> = reps.iter().map(|&rep| vec![rep]).collect();
    let ranked: Vec<(usize, Vec<(f64, usize)>)> = (0..size)
        .filter(|&code| !taken[code])
        .map(|code| {
            let mut near: Vec<(f64, usize)> = reps
                .iter()
                .enumerate()
                .map(|(t, &rep)| ((values[code] - values[rep]).abs(), t))
                .collect();
            near.sort_by(|a, b| lt_order(a.0, b.0).then(a.1.cmp(&b.1)));
            (code, near)
        })
        .collect();
    let contest = |near: &[(f64, usize)]| near[0].0 - near[1.min(anchors - 1)].0;
    let mut contested: Vec<&(usize, Vec<(f64, usize)>)> = ranked.iter().collect();
    contested.sort_by(|a, b| lt_order(contest(&a.1), contest(&b.1)));
    for (code, near) in contested {
        let &(_, target) = near.iter().find(|&&(_, t)| members[t].len() < width)?;
        members[target].push(*code);
    }
    for block in &mut members {
        block.sort_by(|a, b| lt_order(values[*a], values[*b]).then(a.cmp(b)));
    }
    Some((members, reps))
}

/// `_partition_cost`'s routing: Lloyd descent under the block constraint on
/// every 4th sample, then the final nearest-representative routing of all.
fn partition_routing(
    values: &[f64],
    samples: &[f64],
    blocks: &[Vec<usize>],
    seed: Option<Vec<usize>>,
) -> Option<Vec<Vec<f64>>> {
    let coarse: Vec<f64> = samples.iter().copied().step_by(4).collect();
    let mut reps = match seed {
        Some(reps) => reps,
        None => blocks
            .iter()
            .map(|block| {
                let mean = py_sum(block.iter().map(|&m| values[m])) / block.len() as f64;
                first_min(block, |c| Some((values[c] - mean).abs()))
            })
            .collect::<Option<_>>()?,
    };
    let route = |reps: &[usize], source: &[f64]| {
        let mut order: Vec<usize> = (0..reps.len()).collect();
        order.sort_by(|a, b| lt_order(values[reps[*a]], values[reps[*b]]));
        let ladder: Vec<f64> = order.iter().map(|&b| values[reps[b]]).collect();
        let cuts = midpoints(&ladder);
        let mut out: Vec<Vec<f64>> = vec![Vec::new(); blocks.len()];
        for &sample in source {
            out[order[bisect_right(&cuts, sample)]].push(sample);
        }
        out
    };
    let mut routed = route(&reps, &coarse);
    for _ in 0..12 {
        let mut moved = false;
        for (index, block) in blocks.iter().enumerate() {
            let assigned = &routed[index];
            if assigned.is_empty() {
                continue;
            }
            let count = assigned.len() as f64;
            let first = py_sum(assigned.iter().copied());
            let best = first_min(block, |c| {
                Some(count * py_sq(values[c])? - 2.0 * values[c] * first)
            })?;
            if best != reps[index] {
                reps[index] = best;
                moved = true;
            }
        }
        if !moved {
            break;
        }
        routed = route(&reps, &coarse);
    }
    Some(route(&reps, samples))
}

/// `_order_block`: one block into completion order, representative first.
fn order_block(
    values: &[f64],
    block: &[usize],
    assigned: &[f64],
    depth: u32,
) -> Option<Vec<usize>> {
    if depth == 0 {
        return Some(block.to_vec());
    }
    let (low, high) = block.split_at(block.len() / 2);
    let split = (values[*low.last()?] + values[*high.first()?]) / 2.0;
    let low_mass: Vec<f64> = assigned.iter().copied().filter(|&s| s < split).collect();
    let high_mass: Vec<f64> = assigned.iter().copied().filter(|&s| s >= split).collect();
    let left = order_block(values, low, &low_mass, depth - 1)?;
    let right = order_block(values, high, &high_mass, depth - 1)?;
    let (l0, r0) = (*left.first()?, *right.first()?);
    let pick = if assigned.is_empty() {
        // No mass: the candidate nearest zero, ties to the lower code.
        let (a, b) = (values[l0].abs(), values[r0].abs());
        if b < a || (b == a && r0 < l0) { r0 } else { l0 }
    } else {
        first_min(&[l0, r0], |code| {
            try_sum(assigned.iter().map(|s| py_sq(s - values[code])))
        })?
    };
    Some(if pick == l0 {
        [left, right].concat()
    } else {
        [right, left].concat()
    })
}

/// `_emitted_cost`: SSE at `c = 0` of a completed forest's roots.
fn emitted_cost(values: &[f64], samples: &[f64], blocks: &[Vec<usize>]) -> Option<f64> {
    let mut roots = blocks
        .iter()
        .map(|block| block.first().map(|&c| values[c]))
        .collect::<Option<Vec<f64>>>()?;
    roots.sort_by(|a, b| lt_order(*a, *b));
    let cuts = midpoints(&roots);
    try_sum(
        samples
            .iter()
            .map(|&s| py_sq(s - roots[bisect_right(&cuts, s)])),
    )
}

/// `_build_forest_kd`'s blocks: k-d bisection of a k-tuple grid's codes.
pub struct KdGrid<'a> {
    values: &'a [f64],
    keys: &'a [usize],
    arity: usize,
    density: Vec<f64>,
}

impl<'a> KdGrid<'a> {
    /// `None` unless `values` and `keys` are whole arity-`arity` codes.
    pub fn new(values: &'a [f64], keys: &'a [usize], arity: usize) -> Option<Self> {
        if arity == 0
            || values.is_empty()
            || values.len() % arity != 0
            || keys.len() != values.len()
            || !all_finite(values)
        {
            return None;
        }
        // `_code_density`: product-Gaussian mass at each code, sigma = peak / 6.
        let sigma = values.iter().fold(0.0f64, |held, v| held.max(v.abs())) / 6.0;
        let density = values
            .chunks_exact(arity)
            .map(|vector| {
                vector
                    .iter()
                    .try_fold(1.0f64, |mass, v| Some(mass * exp(-0.5 * py_sq(v / sigma)?)))
            })
            .collect::<Option<Vec<f64>>>()?;
        Some(KdGrid {
            values,
            keys,
            arity,
            density,
        })
    }

    fn vector(&self, code: usize) -> &[f64] {
        &self.values[code * self.arity..(code + 1) * self.arity]
    }

    fn key(&self, code: usize) -> &[usize] {
        &self.keys[code * self.arity..(code + 1) * self.arity]
    }

    fn total(&self, codes: &[usize]) -> f64 {
        match py_sum(codes.iter().map(|&c| self.density[c])) {
            0.0 => 1.0,
            total => total,
        }
    }

    fn centroid(&self, codes: &[usize]) -> Vec<f64> {
        let total = self.total(codes);
        (0..self.arity)
            .map(|axis| {
                py_sum(
                    codes
                        .iter()
                        .map(|&c| self.density[c] * self.vector(c)[axis]),
                ) / total
            })
            .collect()
    }

    /// `_kd_bisect`: two equal halves across the widest axis.
    fn bisect(&self, codes: &[usize]) -> Option<(Vec<usize>, Vec<usize>)> {
        let mean = self.centroid(codes);
        let spread =
            (0..self.arity)
                .map(|axis| {
                    try_sum(codes.iter().map(|&c| {
                        Some(self.density[c] * py_sq(self.vector(c)[axis] - mean[axis])?)
                    }))
                })
                .collect::<Option<Vec<f64>>>()?;
        if !all_finite(&spread) {
            return None;
        }
        let axis =
            (1..self.arity).fold(0, |best, i| if spread[i] > spread[best] { i } else { best });
        let mut order = codes.to_vec();
        order.sort_by(|&a, &b| {
            let (va, vb) = (self.vector(a), self.vector(b));
            lt_order(va[axis], vb[axis])
                .then_with(|| {
                    va.iter()
                        .zip(vb)
                        .map(|(x, y)| lt_order(*x, *y))
                        .find(|o| o.is_ne())
                        .unwrap_or(Ordering::Equal)
                })
                .then(a.cmp(&b))
        });
        let high = order.split_off(order.len() / 2);
        Some((order, high))
    }

    /// `_order_block_kd`: completion order, the member nearest the centroid first.
    fn order(&self, codes: &[usize], depth: u32) -> Option<Vec<usize>> {
        if depth == 0 {
            return Some(codes.to_vec());
        }
        let (low, high) = self.bisect(codes)?;
        let left = self.order(&low, depth - 1)?;
        let right = self.order(&high, depth - 1)?;
        let pair = [*left.first()?, *right.first()?];
        let centroid = self.centroid(&pair);
        let mut best: Option<(f64, usize)> = None;
        for code in pair {
            let cost = try_sum(
                self.vector(code)
                    .iter()
                    .zip(&centroid)
                    .map(|(v, m)| py_sq(v - m)),
            )?;
            if best
                .is_none_or(|(held, held_code)| cost < held || (cost == held && code < held_code))
            {
                best = Some((cost, code));
            }
        }
        let (_, pick) = best?;
        Some(if pick == pair[0] {
            [left, right].concat()
        } else {
            [right, left].concat()
        })
    }

    /// The blocks `_build_forest_kd` builds, in anchor order.
    pub fn blocks(&self, anchors: usize, width: usize, depth: u32) -> Option<Vec<Vec<usize>>> {
        let size = self.density.len();
        if depth == 0 || width != 1usize.checked_shl(depth)? || anchors.checked_mul(width)? != size
        {
            return None;
        }
        let mut blocks: Vec<Vec<usize>> = vec![(0..size).collect()];
        while blocks.len() < anchors {
            let mut halves = Vec::with_capacity(2 * blocks.len());
            for block in &blocks {
                let (low, high) = self.bisect(block)?;
                halves.extend([low, high]);
            }
            blocks = halves;
        }
        let mut ordered = blocks
            .iter()
            .map(|block| self.order(block, depth))
            .collect::<Option<Vec<_>>>()?;
        if ordered.iter().any(|block| block.len() != width) {
            return None;
        }
        ordered.sort_by(|a, b| {
            let (ka, kb) = (self.key(a[0]), self.key(b[0]));
            ka.iter()
                .sum::<usize>()
                .cmp(&kb.iter().sum::<usize>())
                .then_with(|| ka.cmp(kb))
        });
        Some(ordered)
    }
}

/// `grid_digest`'s SHA-256 after its text prefix: values as little-endian
/// float64, then the native map (or `none`), then the keys flat, as `<I`.
pub fn grid_digest(
    prefix: &[u8],
    values: &[f64],
    native: Option<&[u32]>,
    keys: &[u32],
) -> [u8; 64] {
    let mut hasher = Sha256::new();
    hasher.update(prefix);
    values.iter().for_each(|v| hasher.update(v.to_le_bytes()));
    hasher.update(b"|native|");
    match native {
        None => hasher.update(b"none"),
        Some(codes) => codes.iter().for_each(|c| hasher.update(c.to_le_bytes())),
    }
    hasher.update(b"|keys|");
    keys.iter().for_each(|k| hasher.update(k.to_le_bytes()));
    let mut hex = [0u8; 64];
    for (pair, byte) in hex.chunks_exact_mut(2).zip(hasher.finalize()) {
        pair[0] = b"0123456789abcdef"[usize::from(byte >> 4)];
        pair[1] = b"0123456789abcdef"[usize::from(byte & 15)];
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sum_is_compensated_like_cpython() {
        assert_eq!(py_sum([1.0, 1e100, 1.0, -1e100]), 2.0);
        assert_eq!(py_sum([]), 0.0);
        assert_eq!(py_sum([-0.0]).to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn square_keeps_cpython_special_cases_and_refuses_range_errors() {
        assert_eq!(py_sq(-0.0).map(f64::to_bits), Some(0.0f64.to_bits()));
        assert_eq!(py_sq(-1.0), Some(1.0));
        assert_eq!(py_sq(-3.0), Some(9.0));
        assert_eq!(py_sq(1e200), None);
        assert_eq!(py_sq(1e-200), None);
    }

    #[test]
    fn bisect_is_right_sided() {
        assert_eq!(bisect_right(&[1.0, 2.0, 2.0, 3.0], 2.0), 3);
        assert_eq!(bisect_right(&[], 2.0), 0);
    }

    #[test]
    fn first_min_keeps_the_first_tie() {
        assert_eq!(
            first_min(&[3usize, 1, 2], |c| Some((c % 2) as f64)),
            Some(2)
        );
        assert_eq!(first_min(&[5usize, 7], |_| Some(0.0)), Some(5));
    }

    #[test]
    fn scalar_forest_partitions_the_grid() {
        let magnitudes = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let values: Vec<f64> = (0..16)
            .map(|c| {
                if c >> 3 == 1 {
                    -magnitudes[c & 7]
                } else {
                    magnitudes[c & 7]
                }
            })
            .collect();
        let mut order: Vec<usize> = (0..16).collect();
        order.sort_by(|a, b| lt_order(values[*a], values[*b]).then(a.cmp(b)));
        let samples = group_scaled_source(6.0, 16, 1 << 10).unwrap_or_default();
        for (anchors, width, depth) in [(4, 4, 2), (8, 2, 1)] {
            let blocks = scalar_blocks(&values, &order, &samples, anchors, width, depth);
            let mut codes: Vec<usize> = blocks.iter().flatten().flatten().copied().collect();
            codes.sort_unstable();
            assert_eq!(codes, (0..16).collect::<Vec<_>>());
        }
    }

    #[test]
    fn refusals_are_refusals() {
        assert_eq!(lloyd_levels(&[], 4, 10), None);
        assert_eq!(lloyd_levels(&[0.0, f64::NAN], 4, 10), None);
        assert_eq!(lloyd_levels(&[0.0, 1.0], 1, 10), None);
        assert_eq!(group_scaled_source(6.0, 0, 64), None);
        assert!(scalar_blocks(&[0.0, 1.0], &[0, 0], &[0.5], 1, 2, 1).is_none());
        assert!(KdGrid::new(&[0.0, 1.0, 2.0], &[0, 1, 2], 2).is_none());
    }
}
