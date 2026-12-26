// SPDX-License-Identifier: Apache-2.0
// The steps of a global layer's attention that lie further back than the position biases reach: nearly all of the work behind a long text. 32 keys a turn, a meeting every second turn.
// The tensor cores want 512 instructions a warp and turn; everything else stands in their way or costs watts, so there is as little of it as there can be, 220 now:
//   the scores begin at -scale instead of zero, so nothing is subtracted afterwards;
//   the weights are looked at through their sums of four, which are needed anyway, and a step is done over with a new scale in the rare case that one leaves the room of FP16;
//   the weights come out of ex2 already 2^-112 too small: then FP32 has the exponent of FP16, and shifts pack two of them. What is below FP16's least normal number is zero then (ex2 leaves no
//   subnormals), so a row's weights stand high from the start: with the sink at 2^12 a key is lost when it has 2^-26 of the sink's weight or of the largest key's. With the sink at 2^8, as in the near
//   steps, a head that nearly rests on its sink lost 1.4 % of itself (row 2715 of layer 5, card 0). MEASURED on that text seven times over: .23 % of the steps are done again, .06 % before;
//   the keys and values of the turn after the next come from card memory while the values are multiplied: the registers of the scores are free then, and the way is long;
//   where a lane loads and stores in shared memory is made once, two offsets a register.
// MEASURED (one V100, 80 blocks, 126,976 far keys in 8 bits) against the form before, 64 keys a turn and all addresses made anew: 877 rows 13.0 -> 10.3 ms, 256 3.73 -> 3.07, 4,096 65.1 -> 52.7;
// half of it comes from where the numbers lie in shared memory (bring.cuh).
#pragma once
#include "bring.cuh"
#include "mma.cuh"
#include "plan.cuh"

#define INK_BEGIN(ORDER, C, A0, A1, B0, B1, S)                                                                                     \
  asm volatile("mma.sync.aligned.m8n8k4." ORDER ".f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "                 \
               "{%12,%13,%14,%15,%12,%13,%14,%15};\n"                                                                              \
               : "=f"((C)[0]), "=f"((C)[1]), "=f"((C)[2]), "=f"((C)[3]), "=f"((C)[4]), "=f"((C)[5]), "=f"((C)[6]), "=f"((C)[7])    \
               : "r"(A0), "r"(A1), "r"(B0), "r"(B1), "f"((S)[0][0]), "f"((S)[0][1]), "f"((S)[1][0]), "f"((S)[1][1]))

namespace ink {
constexpr float Down = 112.f, Room = 0x1p-96f;  // so many powers of two the weights are too small; the room of FP16, there, for a sum of four of them
constexpr float FarRest = 12.f;                 // log2 of the sink's weight at the start, and of a row's largest after it was given a new scale
constexpr float Cut = 0.7213f / 2048;           // what cutting off the last bits takes away in the mean, relative

__device__ __forceinline__ unsigned packed(float a, float b) {
  return (__float_as_uint(a) >> 13) | ((__float_as_uint(b) << 3) & 0xffff0000u);
}
__device__ __forceinline__ float twin(float x) {  // a second register with the same number: the tensor cores read registers in pairs
  float y;
  asm("mov.b32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// `turns` times 32 keys, an even number. raw: the shared memory; a ring of four Turns lies at byte 0, the first two are there already; the weights from byte Weights on, [8 warps][2 heads][WeightRoom]
// of 16 bytes. bring: what this lane brings of keys and values; from: its first bytes of the first turn. o, sum, ref as in attend.cu; sum is zero before. All addresses are plain sums of raw and a
// number, so that the compiler sees shared memory.
template <unsigned Weights, class B>
__device__ __forceinline__ void far_steps(unsigned char* const raw, const B& bring, const char* const from, const int lane, const int warp, const int turns, const unsigned (&q)[2][Head / 2],
                                          float (&o)[2][4][8], float (&sum)[2][2], float (&ref)[2][2]) {
  const int low = lane & 3, high = lane >> 4, quad = (lane >> 2) & 3, row = low + 4 * high, r0 = (lane & 1) + 4 * high, side = (lane >> 1) & 1;
  // Where this lane loads and stores in shared memory, two offsets in bytes a register. They go through a shuffle of the lane with itself, which the compiler does not see through: else it makes them
  // anew from the thread's number in every turn.
  auto kept = [&](unsigned a, unsigned b) { return __shfl_sync(0xffffffffu, a | b << 16, lane); };
  const unsigned loads = kept(key_at(8 * quad + row) * 16, (StepRoom + value_at((low & 1) + 2 * (low & 2)) + value_place(4 * quad + high)) * 16);
  const unsigned stores = kept((high * StepRoom + bring.at) * 16, (warp * 2 * WeightRoom + weight_at(r0)) * 16 + (2 * quad + side) * 8);
  const unsigned my_weights = kept((warp * 2 * WeightRoom + weight_at(row)) * 16, 0);
  auto shared = [&](unsigned at) { return reinterpret_cast<uint4*>(raw + at); };
  auto place = [&](int turn) { return (turn & 3) * unsigned(sizeof(Turn)); };
  const char* ahead = from + B::Step;  // the turn after the next, as far as there is one
  float seen[2][2] = {};
#pragma unroll 1
  for (int turn = 0; turn < turns; turn++) {
    if (!(turn & 1)) __syncthreads();  // these two turns' keys are whole, the places of the two before are free
    const uint4* const keys = shared(place(turn) + (loads & 0xffff));
    float c[2][8], four[2][2];
#pragma unroll 1
    for (;;) {
      float start[2][2][2];
#pragma unroll
      for (int i = 0; i < 4; i++) start[i >> 1][i & 1][0] = -ref[i >> 1][i & 1] - (Down - Cut * Log2e), start[i >> 1][i & 1][1] = twin(start[i >> 1][i & 1][0]);
#pragma unroll
      for (int i = 0; i < Head / 8; i++) {
        const uint4 k = keys[i];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          if (i) INK_STEP("row.col", c[h], q[h][4 * i], q[h][4 * i + 1], k.x, k.y);
          else INK_BEGIN("row.col", c[h], q[h][0], q[h][1], k.x, k.y, start[h]);
        }
#pragma unroll
        for (int h = 0; h < 2; h++) INK_STEP("row.col", c[h], q[h][4 * i + 2], q[h][4 * i + 3], k.z, k.w);
      }
      float most = 0.f;
#pragma unroll
      for (int h = 0; h < 2; h++) {
#pragma unroll
        for (int e = 0; e < 8; e++) c[h][e] = ex2(c[h][e]);
#pragma unroll
        for (int k = 0; k < 2; k++) four[h][k] = (c[h][2 * k] + c[h][2 * k + 1]) + (c[h][2 * k + 4] + c[h][2 * k + 5]), most = fmaxf(most, four[h][k]);
      }
      if (!__any_sync(0xffffffffu, most >= Room)) break;
      // Rare: a row's largest weight does not fit into FP16. The row gets a new scale, what it has summed so far with it, and the scores are made again.
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int k = 0; k < 2; k++) {
          float top = four[h][k];
#pragma unroll
          for (int x = 2; x < 16; x <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, x));
          const float d = top >= Room ? log2of(top) + (Down - FarRest) : 0.f, f = ex2(-d);
          ref[h][k] += d;
          if (BREAK == 19) continue;
          seen[h][k] *= f;
#pragma unroll
          for (int e = 0; e < 4; e++)
#pragma unroll
            for (int g = 0; g < 4; g++) o[h][g][2 * k + (e & 1) + 4 * (e >> 1)] *= f;
        }
    }
    uint2* const weights = reinterpret_cast<uint2*>(shared(Weights + (stores >> 16)));
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int k = 0; k < 2; k++) {
        seen[h][k] += four[h][k];
        weights[(h * WeightRoom + weight_at(2 * k)) * 2] = make_uint2(packed(c[h][2 * k], c[h][2 * k + 1]), packed(c[h][2 * k + 4], c[h][2 * k + 5]));
      }
    __syncwarp();
    if (turn + 2 < turns) ahead += B::Step;
    typename B::Piece next[B::Loads];  // of the turn after the next; behind the last turn its own once more, and nobody looks at them
#pragma unroll
    for (int part = 0; part < B::Loads; part++) next[part] = bring.ask(ahead, part);
    const uint4* values = shared(place(BREAK == 20 ? turn ^ 1 : turn) + (loads >> 16));
    const uint4* weight = shared(Weights + my_weights);
#pragma unroll 1
    for (int g = 0; g < 4; g++, values += EightKeys, weight++) {
      const uint4 w0 = weight[0], w1 = weight[WeightRoom];
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const unsigned a0 = j ? w0.z : w0.x, a1 = j ? w0.w : w0.y, b0 = j ? w1.z : w1.x, b1 = j ? w1.w : w1.y;
#pragma unroll
        for (int u = 0; u < 2; u++) {
          const uint4 v = values[value_at(2 * j) + 2 * u];  // rows 0 1 4 5 and 2 3 6 7 of each eight
          INK_STEP("row.row", o[0][2 * u], a0, a1, v.x, v.y);
          INK_STEP("row.row", o[1][2 * u], b0, b1, v.x, v.y);
          INK_STEP("row.row", o[0][2 * u + 1], a0, a1, v.z, v.w);
          INK_STEP("row.row", o[1][2 * u + 1], b0, b1, v.z, v.w);
        }
      }
    }
#pragma unroll
    for (int part = 0; part < B::Loads; part++) bring.put(shared(place(turn + 2) + (stores & 0xffff)), part, next[part]);
  }
#pragma unroll
  for (int i = 0; i < 4; i++) sum[i >> 1][i & 1] = seen[i >> 1][i & 1] * (0x1p112f / (1.f + Cut));
}
}  // namespace ink
