//! The pure S6b census engine. It returns `None` only for a buffer of the wrong length.

/// `scale_codec.legal_set_digest`'s ordinals for `GroupClass`.
pub const ILLEGAL: u8 = 0;
pub const LEGAL_CANONICAL: u8 = 1;
pub const LEGAL_NONCANONICAL: u8 = 2;
/// 256 base bytes times 256 refinement bytes.
pub const WORDS: usize = 1 << 16;

/// `scale_codec.classify_half(...).legal`: does `2**(base - 127 + delta + clip) * (1 + mantissa/8)`
/// round-trip exactly to a positive finite E4M3FN byte?
///
/// The value is `(8 + m) * 2**(field - 10)` with `field = base - 120 + delta + clip`, which is
/// the E4M3FN exponent field when it lands in 1..=15. Field 15 with mantissa 7 is 480, the
/// banned 0x7F NaN pattern. Below field 1 the value is `((8 + m) >> s) * 2**-9` with
/// `s = 1 - field`, a subnormal exactly when the shift drops no set bit.
fn half_legal(base: u8, delta: u8, mantissa: u8, clip: i32) -> bool {
    if base == 0xFF {
        return false;
    }
    let field = i64::from(base) - 120 + i64::from(delta) + i64::from(clip);
    match field {
        1..=14 => true,
        15 => mantissa != 7,
        -2..=0 => u64::from((8 + mantissa).trailing_zeros()) > field.unsigned_abs(),
        _ => false,
    }
}

/// `scale_codec.classify_group(base, refinement, clip)` as its digest ordinal.
pub fn group_class(base: u8, refinement: u8, clip: i32) -> u8 {
    let (d0, m0) = ((refinement >> 3) & 1, refinement & 7);
    let (d1, m1) = (refinement >> 7, (refinement >> 4) & 7);
    if !(half_legal(base, d0, m0, clip) && half_legal(base, d1, m1, clip)) {
        ILLEGAL
    } else if d0 == 0 || d1 == 0 {
        LEGAL_CANONICAL
    } else {
        LEGAL_NONCANONICAL
    }
}

/// Every word's class in ascending `(base, refinement)` order.
pub fn scale_classes(clip: i32, out: &mut [u8]) -> Option<()> {
    if out.len() != WORDS {
        return None;
    }
    let words =
        (0..=u8::MAX).flat_map(|base| (0..=u8::MAX).map(move |refinement| (base, refinement)));
    for (slot, (base, refinement)) in out.iter_mut().zip(words) {
        *slot = group_class(base, refinement, clip);
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn census_at_clip_zero_counts_every_word() {
        let mut out = vec![0u8; WORDS];
        assert_eq!(scale_classes(0, &mut out), Some(()));
        let count = |class| out.iter().filter(|&&c| c == class).count();
        assert_eq!(
            count(ILLEGAL) + count(LEGAL_CANONICAL) + count(LEGAL_NONCANONICAL),
            WORDS
        );
        assert_eq!(group_class(0xFF, 0, 0), ILLEGAL);
        // 2**(127 - 127) * 1 == 1.0 is 0x38, a normal E4M3FN byte, on both halves.
        assert_eq!(group_class(127, 0, 0), LEGAL_CANONICAL);
        assert_eq!(group_class(127, 0x88, 0), LEGAL_NONCANONICAL);
        // 2**(135 - 127) * (1 + 7/8) == 480 is the banned 0x7F pattern.
        assert_eq!(group_class(135, 0x07, 0), ILLEGAL);
        assert_eq!(group_class(135, 0x06, 0), LEGAL_CANONICAL);
    }

    #[test]
    fn census_refuses_a_short_buffer() {
        assert_eq!(scale_classes(0, &mut [0u8; 3]), None);
    }

    #[test]
    fn subnormals_are_legal_only_when_exact() {
        // field = base - 120: base 118 is field -2, s = 3, so only mantissa 0 (8 >> 3 == 1) is exact.
        assert!(half_legal(118, 0, 0, 0));
        assert!(!half_legal(118, 0, 4, 0));
        assert!(half_legal(119, 0, 4, 0));
        assert!(!half_legal(117, 0, 0, 0));
        assert!(!half_legal(100, 0, 0, i32::MIN));
        assert!(!half_legal(100, 0, 0, i32::MAX));
    }
}
