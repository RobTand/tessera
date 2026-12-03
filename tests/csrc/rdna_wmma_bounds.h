#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

struct RdnaWmmaBounds { float lo, hi; };

inline bool rdna_negative_zero_product(float a, float b) {
    return (a == 0.f || b == 0.f) && std::signbit(a) != std::signbit(b);
}

// probe_atoms checks two FP32 epsilons per unit of absolute product mass on the actual GPU.
// A term traverses at most ceil(G/S) atoms and S-1 round-to-nearest FP32 adds.
inline RdnaWmmaBounds rdna_wmma_bounds_one(float dot, float mass, bool negative_zero, int k, int splits) {
    if (!std::isfinite(dot) || !std::isfinite(mass)) return {dot, dot};
    RdnaWmmaBounds b{dot, dot};
    if (mass > std::abs(dot)) {
        int atoms = (k / 16 + splits - 1) / splits;
        constexpr double atom_error = 2.0 * std::numeric_limits<float>::epsilon();
        double t = atoms * atom_error + std::ldexp(double(splits - 1), -24);
        // gamma bounds the product of the successive (1 + error) factors.
        double radius = atoms == 1 && splits == 1 ? mass * t : mass * t / (1 - t);
        double lo = dot - radius, hi = dot + radius;
        b = {float(lo), float(hi)};
        if (b.lo < lo) b.lo = std::nextafter(b.lo, dot);
        if (b.hi > hi) b.hi = std::nextafter(b.hi, dot);
    }
    if (negative_zero && mass > 0) {
        b.lo = std::nextafter(b.lo, -INFINITY);
        b.hi = std::nextafter(b.hi, INFINITY);
    }
    return b;
}
