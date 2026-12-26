// SPDX-License-Identifier: Apache-2.0
// The attention of a chunk of reading (DESIGN.md section 2, steps 2 and 4) on the tensor cores of sm_70. README.md tells how it is laid out and why.
#include <cstddef>

#include "read_attend.h"
#include "far.cuh"
#include "mma.cuh"
#include "plan.cuh"

namespace {
using namespace ink;
constexpr float Root = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float Ceiling = 15.f, Rest = 8.f;   // of log2 of a weight before the division: above Ceiling a row's scale moves so that its largest is Rest

struct Work {
  union {
    struct {
      Turn step[2];  // the step at work and the next one
      union {
        uint4 query[8][2][8][17];    // only while an item begins
        uint2 bias[8][2][8][16][2];  // [warp][head][row][block of 8 distances, modulo 16][four keys]
      };
    };
    Turn ring[4];  // of far steps: the two turns at work and the next two
  };
  uint4 weight[8][2][WeightRoom];  // [warp][head], row r from weight_at(r) on, eight keys a place: 2^(score - ref), FP16; a near step has 32 keys, a far step 64
  uint4 rel[8][2][8][2];     // [warp][head][row]: r after clip and scales, times log2 e
};
struct End {  // while an item ends
  float value[8][2][8][Head];  // [warp][head][row]
  float2 weight[8][2][8];      // sum, ref
};
constexpr int SharedBytes = sizeof(Work) > sizeof(End) ? sizeof(Work) : sizeof(End);
static_assert(SharedBytes <= 96 * 1024);

__device__ __forceinline__ bool any(bool x) { return __any_sync(0xffffffffu, x); }
__device__ __forceinline__ uint4 four(const float2 (&v)[4], float f) {
  return make_uint4(halves(v[0].x * f, v[0].y * f), halves(v[1].x * f, v[1].y * f), halves(v[2].x * f, v[2].y * f), halves(v[3].x * f, v[3].y * f));
}
// Eight halves times eight scales; ss gets their squares.
__device__ __forceinline__ void scaled(const half* from, const float* scale, float2 (&v)[4], float& ss) {
  const uint4 w = __ldg(reinterpret_cast<const uint4*>(from));
  const float4 a = __ldg(reinterpret_cast<const float4*>(scale)), b = __ldg(reinterpret_cast<const float4*>(scale) + 1);
  const float2 w0 = floats(w.x), w1 = floats(w.y), w2 = floats(w.z), w3 = floats(w.w);
  v[0] = {w0.x * a.x, w0.y * a.y}, v[1] = {w1.x * a.z, w1.y * a.w}, v[2] = {w2.x * b.x, w2.y * b.y}, v[3] = {w3.x * b.z, w3.y * b.w};
#pragma unroll
  for (int i = 0; i < 4; i++) ss = fmaf(v[i].x, v[i].x, fmaf(v[i].y, v[i].y, ss));
}

template <bool Global>
__global__ void __launch_bounds__(256, 1) attention(const ReadAttend a) {
  extern __shared__ __align__(128) unsigned char raw[];
  Work& m = *reinterpret_cast<Work*>(raw);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int low = lane & 3, high = lane >> 4, quad = (lane >> 2) & 3, row = low + 4 * high, r0 = (lane & 1) + 4 * high, side = (lane >> 1) & 1;
  const Plan plan(a);
  const int tall = Global ? a.cap : OldRows + a.rows + PastRows;  // rows of one head's keys
  const int shift = Global ? 0 : OldRows - plan.pos;              // from a position to its row there
  const Place end = plan.cut(blockIdx.x + 1);
  for (Place here = plan.cut(blockIdx.x); here.before(end); here = {here.item + 1, 0}) {
    const int pair = plan.pair(here.item), rows = plan.block(here.item) * ItemRows, first = plan.pos + rows;
    const int last = plan.low(rows / ItemRows) + (here.item == end.item ? end.step : plan.steps(rows / ItemRows));  // one past the share's last step
    int t = plan.low(rows / ItemRows) + here.step;
    const bool begins = here.step == 0, ends = here.item != end.item;
    using Brings = Bring<Global && KV8>;
    constexpr int Loads = Brings::Loads;
    const Brings bring(Global ? slot_of(a) : a.work, high * KeyHeadsCard + pair / 3, tall, shift, lane, warp);
    uint4* const to = &(high ? m.step[0].values : m.step[0].keys)[bring.at];
    auto put = [&](int buffer, int part, const typename Brings::Piece& v) { bring.put(to + buffer * (sizeof(Turn) / 16), part, v); };
    // Steps of 64 keys which no bias reaches: all their keys are Reach and more before the item's first row.
    const int far = Global ? max(0, (min(last, (first - (Reach - 1)) >> 5) - t) >> 1) : 0;
#pragma unroll
    for (int part = 0; part < Loads; part++) put(0, part, bring.fetch(t, part));
    if (far)
#pragma unroll
      for (int part = 0; part < Loads; part++) put(1, part, bring.fetch(t + 1, part));

    // The item's queries: a warp has the rows first + warp + 8 j of both heads, a lane row j. Each group of eight lanes scales a quarter of the 128 channels.
    unsigned q[2][Head / 2];
    float o[2][4][8], sum[2][2], ref[2][2];  // the tensor cores' sums of values; for the lane's rows r0 and r0 + 2: weight seen by this lane, and its scale
    {
      const int at = rows + warp + 8 * row;
      const half* const y = reinterpret_cast<const half*>(a.y) + (int64_t)min(at, plan.live - 1) * WideOut;
      const float alive = at < plan.live ? 1.f : 0.f;
      const float tau = Global ? 1.f + 0.1f * 0.6931471805599453f * log2of(fmaxf((plan.pos + at + 1) * (1.f / 8192.f), 1.f)) : 1.f;
#pragma unroll 1
      for (int h = 0; h < 2; h++) {
        const int head = 2 * pair + h;
        float2 v[4][4], u[4];
        float ss = 0.f, rr = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) scaled(y + AtQ + head * Head + quad * 32 + i * 8, a.q_scale + head * Head + quad * 32 + i * 8, v[i], ss);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float f = fminf(1.f, 22.627416997969522f * over(root(ss) + 1e-6f)) * tau * (Root * Log2e) * alive;
#pragma unroll
        for (int i = 0; i < 4; i++) m.query[warp][h][row][quad * 4 + i] = four(v[i], f);
        const int side8 = quad & 1;  // r has 16 numbers
        scaled(y + AtR + head * Rel + side8 * 8, a.r_scale + head * Rel + side8 * 8, u, rr);
        rr += __shfl_xor_sync(0xffffffffu, rr, 4);
        m.rel[warp][h][row][side8] = four(u, fminf(1.f, 8.f * over(root(rr) + 1e-6f)) * (BREAK == 7 ? 1.f : tau) * Log2e * alive);
      }
#pragma unroll
      for (int k = 0; k < 2; k++) {  // the sink sets where the weights of a row begin: a key as strong as it gets 2^Rest, or 2^FarRest where far steps come first
        const half* const sink = reinterpret_cast<const half*>(a.y) + (int64_t)min(rows + warp + 8 * (r0 + 2 * k), plan.live - 1) * WideOut + AtSink + 2 * pair;
#pragma unroll
        for (int h = 0; h < 2; h++) ref[h][k] = __half2float(sink[h]) * Log2e - (far && BREAK != 27 ? FarRest : Rest), sum[h][k] = 0.f;
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < Head / 4; i++) {
        const uint4 w = m.query[warp][i / 16][row][i % 16];
        unsigned* const to_ = &q[i / 16][i % 16 * 4];
        to_[0] = w.x, to_[1] = w.y, to_[2] = w.z, to_[3] = w.w;
      }
#pragma unroll
      for (int i = 0; i < 64; i++) o[i / 32][i / 8 % 4][i % 8] = 0.f;
    }

    if (far) {
      far_steps<offsetof(Work, weight)>(raw, bring, bring.from + (int64_t)t * Brings::Step, lane, warp, 2 * far, q, o, sum, ref);
      t += 2 * far;
      __syncthreads();  // another warp may still read the last far step
      if (t < last) {
#pragma unroll
        for (int part = 0; part < Loads; part++) put(0, part, bring.fetch(t, part));
      }
    }

    // Distances: the row first + warp + 8 j and the key 32 t + 8 g + c are 8 (alpha - 4 t + j - g) + beta - c apart.
    const int alpha = (first + warp) >> 3, beta = (first + warp) & 7;
    int fresh = 1;  // no biases there yet
    int buffer = 0;
#pragma unroll 1
    for (; t < last; t++) {
      __syncthreads();  // the keys of this step are whole; the other buffer is free, and so is where the queries were
      const bool more = t + 1 < last;
      float c[2][8];
      if (!Global || first - (t * StepKeys + StepKeys - 1) < Reach) {
        // Biases of the rows of the warp in blocks of eight distances, four blocks at a time, a quad each, into the ring. A step needs base - 3 .. base + 7.
        const int base = alpha - 4 * t;
#pragma unroll 1
        for (int four_ = fresh ? base + 4 : base - 4; four_ >= base - 4; four_ -= 4) {
          const int block = four_ + quad;
          const uint4* const table = reinterpret_cast<const uint4*>(a.bias) + (8 * block + beta - row + BiasZero + (BREAK == 4)) * 2;
          float f[2][8];
#pragma unroll
          for (int i = 0; i < 16; i++) f[i / 8][i % 8] = 0.f;
#pragma unroll
          for (int i = 0; i < 2; i++) {
            const uint4 b = __ldg(table + i);
#pragma unroll
            for (int h = 0; h < 2; h++) {
              const uint4 r = m.rel[warp][h][row][i];
              INK_STEP("row.col", f[h], r.x, r.y, b.x, b.y);
              INK_STEP("row.col", f[h], r.z, r.w, b.z, b.w);
            }
          }
          if (8 * four_ + beta - 7 < 0 || 8 * (four_ + 3) + beta >= Reach) {
#pragma unroll
            for (int e = 0; e < 8; e++) {
              const int d = 8 * block + beta - ((e & 4) + (lane & 2) + (e & 1));
#pragma unroll
              for (int h = 0; h < 2; h++) f[h][e] = d < 0 ? -INFINITY : d < Reach + (BREAK == 5) ? f[h][e] : Global ? 0.f : -INFINITY;
            }
          }
#pragma unroll
          for (int h = 0; h < 2; h++) {
            m.bias[warp][h][r0][block & 15][side] = make_uint2(halves(f[h][0], f[h][1]), halves(f[h][4], f[h][5]));
            m.bias[warp][h][r0 + 2][block & 15][side] = make_uint2(halves(f[h][2], f[h][3]), halves(f[h][6], f[h][7]));
          }
        }
        fresh = 0;
        __syncwarp();
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int k = 0; k < 2; k++) {
            const uint2 b = m.bias[warp][h][r0 + 2 * k][(base + r0 + 2 * k - quad) & 15][side];
            const float2 b0 = floats(b.x), b1 = floats(b.y);
            c[h][2 * k] = b0.x - ref[h][k], c[h][2 * k + 1] = b0.y - ref[h][k];
            c[h][2 * k + 4] = b1.x - ref[h][k], c[h][2 * k + 5] = b1.y - ref[h][k];
          }
      } else {
#pragma unroll
        for (int i = 0; i < 16; i++) c[i / 8][i % 8] = -ref[i / 8][(i >> 1) & 1];
      }

      // Scores: a quad has eight keys and the warp's 16 rows.
      const uint4* const keys = m.step[buffer].keys + key_at(8 * quad + row);
      typename Brings::Piece next;
#pragma unroll
      for (int i = 0; i < Head / 8; i++) {
        if (i % (32 / Loads) == 0 && more) {
          if (i) put(buffer ^ 1, 0, next);
          next = bring.fetch(t + 1, i / 8);
        }
        const uint4 k = keys[i];
        INK_STEP("row.col", c[0], q[0][4 * i], q[0][4 * i + 1], k.x, k.y);
        INK_STEP("row.col", c[1], q[1][4 * i], q[1][4 * i + 1], k.x, k.y);
        INK_STEP("row.col", c[0], q[0][4 * i + 2], q[0][4 * i + 3], k.z, k.w);
        INK_STEP("row.col", c[1], q[1][4 * i + 2], q[1][4 * i + 3], k.z, k.w);
      }
      if (more) put(buffer ^ 1, Loads / 2 - 1, next), next = bring.fetch(t + 1, Loads / 2);

      // Weights 2^(score - ref). A row whose largest leaves the room of FP16 gets a new scale, and what it has summed so far with it.
      float most = c[0][0];
#pragma unroll
      for (int i = 1; i < 16; i++) most = fmaxf(most, c[i / 8][i % 8]);
      if (any(most > Ceiling)) {
#pragma unroll
        for (int h = 0; h < 2; h++)
#pragma unroll
          for (int k = 0; k < 2; k++) {
            float top = fmaxf(fmaxf(c[h][2 * k], c[h][2 * k + 1]), fmaxf(c[h][2 * k + 4], c[h][2 * k + 5]));
#pragma unroll
            for (int x = 2; x < 16; x <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, x));
            const float d = top > Ceiling ? top - Rest : 0.f, f = ex2(-d);
            ref[h][k] += d, sum[h][k] *= BREAK == 6 ? 1.f : f;
#pragma unroll
            for (int e = 0; e < 4; e++) {
              const int n = 2 * k + (e & 1) + 4 * (e >> 1);
              c[h][n] -= d;
#pragma unroll
              for (int g = 0; g < 4; g++) o[h][g][n] *= f;
            }
          }
      }
#pragma unroll
      for (int h = 0; h < 2; h++) {
#pragma unroll
        for (int e = 0; e < 8; e++) c[h][e] = ex2(c[h][e]);
        sum[h][0] += (c[h][0] + c[h][1]) + (c[h][4] + c[h][5]);
        sum[h][1] += (c[h][2] + c[h][3]) + (c[h][6] + c[h][7]);
        uint2* const weights = reinterpret_cast<uint2*>(m.weight[warp][h] + weight_at(r0)) + 2 * quad + side;
        weights[0] = make_uint2(halves(c[h][0], c[h][1]), halves(c[h][4], c[h][5]));
        weights[2 * weight_at(2)] = make_uint2(halves(c[h][2], c[h][3]), halves(c[h][6], c[h][7]));
      }
      __syncwarp();

      // Values: a quad has 32 of the 128 channels and all 32 keys, four at a time: 8 g + 2 j + {0, 1, 4, 5}.
      const uint4* const values = m.step[buffer].values + value_at((low & 1) + 2 * (low & 2)) + value_place(4 * quad + high);
#pragma unroll
      for (int g = 0; g < 4; g++) {
        if (g == 2 && more && Loads == 4) put(buffer ^ 1, 2, next), next = bring.fetch(t + 1, 3);
        const uint4 w0 = m.weight[warp][0][weight_at(row) + g], w1 = m.weight[warp][1][weight_at(row) + g];
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const unsigned a0 = j ? w0.z : w0.x, a1 = j ? w0.w : w0.y, b0 = j ? w1.z : w1.x, b1 = j ? w1.w : w1.y;
#pragma unroll
          for (int u = 0; u < 2; u++) {
            const uint4 v = values[g * EightKeys + value_at(2 * j) + 2 * u];
            INK_STEP("row.row", o[0][2 * u], a0, a1, v.x, v.y);
            INK_STEP("row.row", o[1][2 * u], b0, b1, v.x, v.y);
            INK_STEP("row.row", o[0][2 * u + 1], a0, a1, v.z, v.w);
            INK_STEP("row.row", o[1][2 * u + 1], b0, b1, v.z, v.w);
          }
        }
      }
      if (more) put(buffer ^ 1, Loads - 1, next);
      buffer ^= 1;
    }

    // The item, or this block's part of it, ends: the sums change over to whole rows through shared memory; the results go out 16 bytes a lane.
    __syncthreads();
    End& w = *reinterpret_cast<End*>(raw);
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int k = 0; k < 2; k++) {
        float* const value = w.value[warp][h][r0 + 2 * k] + 32 * quad + (lane & 2);
#pragma unroll
        for (int e = 0; e < 8; e++)  // 16 halves of the quad's 32 channels: group of 8 columns, four of them
          *reinterpret_cast<float2*>(value + 16 * (e >> 2) + 4 * ((e >> 1) & 1) + 8 * (e & 1)) = {o[h][e >> 1][2 * k + 4 * (e & 1)], o[h][e >> 1][2 * k + 4 * (e & 1) + 1]};
        float& v = sum[h][k];
#pragma unroll
        for (int x = 2; x < 16; x <<= 1) v += __shfl_xor_sync(0xffffffffu, v, x);
        if (quad == 0 && side == 0) w.weight[warp][h][r0 + 2 * k] = {v, ref[h][k]};
      }
    __syncwarp();
    Part& part = reinterpret_cast<Part*>(a.parts)[blockIdx.x * 2 + begins];
#pragma unroll 1
    for (int n = lane; n < 2 * 8 * Head / 8; n += 32) {  // eight channels: head, row, place
      const int h = n >> 7, r = (n >> 4) & 7, i = n & 15, at = rows + warp + 8 * r;
      const float4 lo = reinterpret_cast<const float4*>(w.value[warp][h][r])[2 * i], hi = reinterpret_cast<const float4*>(w.value[warp][h][r])[2 * i + 1];
      const float2 s = w.weight[warp][h][r];
      if (!(begins && ends)) {
        const float z = s.x > 0.f ? over(s.x) : 0.f;
        part.mean[h][warp + 8 * r][i] = make_uint4(halves(lo.x * z, lo.y * z), halves(lo.z * z, lo.w * z), halves(hi.x * z, hi.y * z), halves(hi.z * z, hi.w * z));
        if (i == 0) part.weight[h][warp + 8 * r] = s;
      } else if (at < plan.live || BREAK == 9) {
        const uint16_t* const y = a.y + (int64_t)at * WideOut;
        const float sink = BREAK == 8 ? 0.f : ex2(__half2float(reinterpret_cast<const half*>(y)[AtSink + 2 * pair + h]) * Log2e - s.y);
        const int column = (2 * pair + h) * Head + 8 * i;
        *reinterpret_cast<uint4*>(a.out + (int64_t)at * (HeadsCard * Head) + column) = gated(lo, hi, over(s.x + sink), __ldg(reinterpret_cast<const uint4*>(y + AtGate + column)));
      }
    }
    if (!ends) break;
    __syncthreads();  // the next item's keys go where another warp's results may still lie
  }
}
}  // namespace

extern "C" int64_t inkling2_read_parts_bytes(int blocks) { return (int64_t)blocks * 2 * sizeof(Part); }

extern "C" int inkling2_read_attend(const ReadAttend* a, cudaStream_t stream) {
  if (!sound(a)) return cudaErrorInvalidValue;
  const auto kernel = a->cap ? attention<true> : attention<false>;
  const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes);
  if (e != cudaSuccess) return e;
  kernel<<<a->blocks, 256, SharedBytes, stream>>>(*a);
  return cudaGetLastError();
}
