// SPDX-License-Identifier: Apache-2.0
// For decode/tests/test_inkling2_dense.py: every bit pattern through tile.cuh's packing and back.
#include <cuda_runtime.h>
#include "tile.cuh"
using namespace ink_dense;
// i: any 16-bit pattern. out[0][i]: escape. out[1 + place][i]: the pattern (what 12 bits keep of it) through close12 and open12 at each of four places, beside other
// numbers. out[5 + place][i]: the same for 11 bits and sixteen places. All ones where a neighbour changed.
__global__ void probe(unsigned* out) {
  const unsigned i = blockIdx.x * 256 + threadIdx.x, other = (i * 40503u + 12345u) & 0xffffu;
  out[i] = escape(i | other << 16) & 0xffffu;
  for (int place = 0; place < 20; ++place) {
    const unsigned kept = place < 4 ? Kept12 : Kept11;
    const int at = place < 4 ? place : place - 4;
    unsigned p[16], q[16] = {}, w[11], bad = 0;
    for (int j = 0; j < 16; ++j) p[j] = ((other * (2 * j + 3)) & 0xffffu | (other * (2 * j + 5)) << 16) & kept;
    p[at] = (i | ((~i & 0xffffu) << 16)) & kept;
    if (place < 4) close12(p, 0, w[0], w[1], w[2]), open12(w[0], w[1], w[2], q, 0);
    else close11(p, w), open11(w, q);
    for (int j = 0; j < (place < 4 ? 4 : 16); ++j) bad |= p[j] ^ q[j];
    out[65536 * (place + 1) + i] = bad ? 0xffffffffu : q[at] & 0xffffu;
  }
}
// 9 and 8 bits: every code with every factor, at each of the 32 places of a unit, beside other codes: out[factor][code]: the FP16 bits, all ones where places differ.
template <int Bits>
__global__ void product(unsigned* out) {
  constexpr unsigned Codes = 1u << Bits;
  const unsigned factor = blockIdx.x, code = threadIdx.x;
  unsigned seen = 0, same = 1;
  for (int place = 0; place < 32; ++place) {
    unsigned p[16] = {}, w[Bits], q[16];
    for (unsigned i = 0; i < 32; ++i) p[i / 2] |= (i == place ? code : (code * 40503u + i * 12345u) >> 4 & (Codes - 1)) << (16 * (i % 2));
    if constexpr (Bits == 9) close9(p, w); else close8(p, w);
    open<Bits>(w, factor, q);
    const unsigned got = q[place / 2] >> (16 * (place % 2)) & 0xffffu;
    same &= place == 0 || got == seen, seen = got;
  }
  out[factor * Codes + code] = same ? seen : 0xffffffffu;
}
extern "C" int run(unsigned* out, cudaStream_t s) { probe<<<256, 256, 0, s>>>(out); return cudaGetLastError(); }
extern "C" int nine(unsigned* out, cudaStream_t s) { product<9><<<256, 512, 0, s>>>(out); return cudaGetLastError(); }
extern "C" int eight(unsigned* out, cudaStream_t s) { product<8><<<256, 256, 0, s>>>(out); return cudaGetLastError(); }
