// Copyright 2026 Vyrgi Rapabel Fevalend
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <immintrin.h>

#if defined(_WIN32)
#define M2S_EXPORT __declspec(dllexport)
#else
#define M2S_EXPORT __attribute__((visibility("default")))
#endif

// Each word holds two 16-bit bitplanes: positive below, negative above.
extern "C" M2S_EXPORT void m2s_matvec(const uint32_t* packed, const int16_t* input,
                                       float* output, int rows, int columns, int threads) {
    const __m256i lane = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128,
                                         256, 512, 1024, 2048, 4096, 8192, 16384, -32768);
    const int chunks = columns / 16;
    #pragma omp parallel for schedule(static) if(threads > 1) num_threads(threads)
    for (int row = 0; row < rows; ++row) {
        __m256i sums = _mm256_setzero_si256();
        const uint32_t* weights = packed + row * chunks;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const uint32_t word = weights[chunk];
            const auto pos_bits = _mm256_set1_epi16(static_cast<int16_t>(word));
            const auto neg_bits = _mm256_set1_epi16(static_cast<int16_t>(word >> 16));
            const auto pos = _mm256_cmpeq_epi16(_mm256_and_si256(pos_bits, lane), lane);
            const auto neg = _mm256_cmpeq_epi16(_mm256_and_si256(neg_bits, lane), lane);
            const auto ternary = _mm256_sub_epi16(neg, pos);
            const auto activation = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + chunk * 16));
            sums = _mm256_add_epi32(sums, _mm256_madd_epi16(activation, ternary));
        }
        auto sum = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
        sum = _mm_hadd_epi32(sum, sum);
        sum = _mm_hadd_epi32(sum, sum);
        output[row] = static_cast<float>(_mm_cvtsi128_si32(sum));
    }
}
