// SPDX-License-Identifier: Apache-2.0
// The multiplies of a chunk of reading, y[rows][..] = x[rows][k] W^T, on the tensor cores of sm_70. W lies as decode/kernels/inkling2_dense/tile.cuh says:
// [tile of 32 rows of W][32 inputs][4 loads][32 lanes][16 bytes], each row of W times a power of two that is taken back here at the end.
//
// A warp has 32 rows of x and up to four tiles, 32 sums a lane and tile; a block has 8 warps, the whole of a unit's registers: Groups groups of 32 rows, each of 8 / Groups equal parts of the inputs.
// So a launch goes over the card's 80 units in rounds, and one block more than 80 costs a whole round. Which form fills them best depends on the rows that are alive, and those a recorded launch
// learns when it runs: every block looks its form up by them.
// The weights come straight from card memory: the warps of a block that need the same ones find them in the L1 cache. x goes through shared memory, 32 inputs
// at a time and in two places, because 32 lanes of a warp share 8 rows.
#include "../../../decode/kernels/inkling2_dense/tile.cuh"
#include <algorithm>

#include "read_attend.h"
#include "mma.cuh"

namespace {
using namespace ink;
constexpr int Tile = ink_dense::Tile, Unit = ink_dense::Unit, Warps = 8;

struct Form {
  int groups, tiles;
  int turn, start;  // what a round of its blocks takes on a V100, nanoseconds: for a tile and 32 inputs, and beside those
};
// MEASURED 2026-12-26 on V100s at 64 to 4,096 rows, between a card out of a rest and a hot one: 1 to 15 rounds, most within a tenth of this.
constexpr Form Forms[] = {{8, 4, 476, 14800}, {8, 3, 508, 15200}, {8, 2, 604, 15600}, {4, 3, 510, 9800}, {4, 2, 661, 6000}, {2, 3, 672, 6500}, {2, 2, 659, 8700}};
constexpr int Short = 1024;           // longer graphs take only forms of one part, which read a weight once for 256 rows; the others take a hot card up to a quarter longer (MEASURED 18:03Z)
constexpr int Band = 64, Bands = 64;  // the form is looked up by the live rows, 64 to a band, up to 4,096

// Shared memory of a block: two places for the rows of x its warps are at; behind the loop the sums of the later parts. In what is left of its 128 KB a unit keeps the weights for the other warps of
// the block: with 72 KB for every form 4,096 rows took a hot card 8 % longer (MEASURED 2026-12-26 11:54Z).
__host__ __device__ constexpr int room_of(int groups, int tiles) {
  const int x = Warps * 2 * 4 * 32 * 16, sums = (Warps - groups) * tiles * 8 * 32 * 16;
  return x > sums ? x : sums;
}

struct Work {
  const Round* head;
  const uint4* code;
  const float* scale;
  const uint4* x[3];
  uint16_t* y[4];
  int cut[4];     // tiles between two of these have one x and no block has tiles from both sides of one: all of W, or its three groups
  int first[3];   // the first tile of each group,
  int column[3];  // and its first column less 32 times that
  int k, rows, ld, last;
  uint8_t form[Bands];  // 16 groups + tiles
};

__host__ __device__ constexpr int up(int a, int b) { return (a + b - 1) / b; }
__device__ __forceinline__ uint4 fetch(const uint4* p) { return __ldg(p); }
// The compiler puts a load it knows (__ldg) off to shortly before its first use, wherever it stands in the source. It does not move one of these over a meeting of the warp.
__device__ __forceinline__ uint4 ask_four(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

// 32 rows by 32 columns: x four times 8 rows, w 32 columns, eight inputs.
__device__ __forceinline__ void eat(float (&s)[4][8], const uint4 (&x)[4], uint4 w) {
#pragma unroll
  for (int i = 0; i < 4; i++) INK_STEP("row.col", s[i], x[i].x, x[i].y, w.x, w.y);
#pragma unroll
  for (int i = 0; i < 4; i++) INK_STEP("row.col", s[i], x[i].z, x[i].w, w.z, w.w);
}

extern __shared__ __align__(128) unsigned char raw[];

// One block: the rows from `top` on and `Tiles` tiles from `tile` on, all of one group, whose input is x.
template <int K, int Groups, int Tiles>
__device__ __forceinline__ void share(const Work& a, const uint4* const x, const int tile, const int top) {
  constexpr int Parts = Warps / Groups, Turns = K / Unit / Parts, Packets = K / 8, Next = K / Unit * 128;  // from a row of x to the next and from a tile to the next, in 16 bytes
  static_assert(Groups * Parts == Warps && Turns * Unit * Parts == K);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n = (lane & 3) + 4 * (lane >> 4), quad = (lane >> 2) & 3;
  const int part = warp / Groups, row0 = top + warp % Groups * 32;
  // x: a load brings eight rows of 64 bytes, lane / 4 the row, lane % 4 the eight inputs. In shared memory [warp][place][eight inputs][row]: of the e-th eight inputs row r lies at r ^ 2 e, so that
  // eight neighbours put their four eights of two rows down at eight places modulo 128 bytes (bring.cuh says why). Every field of the address has bits of its own. A lane's offsets go through a
  // shuffle: the compiler does not see that they hang on the thread's number alone, else it makes them anew every turn.
  using Room = uint4[2][4][32];
  constexpr unsigned Place = sizeof(Room) / 2, Eight = Place / 4;
  const unsigned to = __shfl_sync(0xffffffffu, warp * unsigned(sizeof(Room)) + lane % 4 * Eight + (lane / 4 ^ 2 * (lane % 4)) * 16, lane);
  unsigned at = __shfl_sync(0xffffffffu, warp * unsigned(sizeof(Room)) + n * 16, lane);
  auto put = [&](unsigned place, int eight, uint4 u) { *reinterpret_cast<uint4*>(raw + ((to ^ place) + eight * 128)) = u; };  // eight: which eight rows of the 32
  const uint4* w = a.code + (size_t)tile * Next + part * Turns * 128 + lane;
  const uint4* from = x + (size_t)(row0 + lane / 4) * Packets + part * Turns * 4 + lane % 4;
  uint4 next_w[4][Tiles], next_x[4];
  float sum[Tiles][4][8] = {};
  auto weights = [&](int s) {
#pragma unroll
    for (int j = 0; j < Tiles; j++) next_w[s][j] = ask_four(w + (BREAK == 12 && j == 1 ? 0 : j) * Next + s * 32);
  };
  auto rows = [&] {
#pragma unroll
    for (int i = 0; i < 4; i++) next_x[i] = ask_four(from + 8 * i * Packets);
  };
#pragma unroll
  for (int i = 0; i < 4; i++) put(0, i, fetch(from + 8 * i * Packets));
  from += 4;
  rows();
  weights(0), weights(1);
  __syncwarp();
  // A turn is 32 inputs in four steps. The assembler hangs all card loads of a loop on one barrier, and a load that finds its line in the first cache still comes back behind those asked for before it:
  // whoever waits for one load waits for the last that was asked for. So they are asked for in two batches a turn, each behind the wait for the one before it and with two steps of products until the
  // next. MEASURED 2026-12-26 17:38Z on a V100, clocks of a turn with three / two tiles: 1,969 / 1,559, with loads behind every step 2,391 / 1,832; the products alone take 512 a tile.
#pragma unroll 1
  for (int k = 0; k < Turns - (BREAK == 14); k++) {
#pragma unroll
    for (int s = 0; s < 4; s++) {
      uint4 v[4];  // the lane's row of each eight, eight inputs
      __syncwarp();
      if (s == 0 && k) at ^= Place;
#pragma unroll
      for (int i = 0; i < 4; i++) v[i] = *reinterpret_cast<const uint4*>(raw + ((at ^ (s * Eight + s * 32)) + i * 128));
      __syncwarp();
#pragma unroll
      for (int j = 0; j < Tiles; j++) {
        if (j == (Tiles > 1)) {  // all that was asked for before is here
          __syncwarp();
          if (s == 0) weights(2), weights(3);  // for two steps later
          if (s == 2) {                        // the next turn's rows go where the last turn's were; its first weights, and the rows behind them
#pragma unroll
            for (int i = 0; i < 4; i++) put((~k & 1) * Place, i, next_x[i]);
            if (k + 1 < Turns) w += 128;  // the last turns ask once more for what they have, and nobody looks at it
            if (k + 2 < Turns) from += 4;
            weights(0), weights(1);
            rows();
          }
          __syncwarp();
        }
        eat(sum[j], v, next_w[s][j]);
      }
      __syncwarp();
    }
  }

  static_assert(room_of(Groups, Tiles) >= int(Warps * sizeof(Room)));
  if (Parts > 1) {  // the later parts hand their sums to the first, which adds them in their order
    auto rest = reinterpret_cast<float4(*)[Tiles * 8][32]>(raw);  // [warp - Groups][four sums][lane]
    static_assert(room_of(Groups, Tiles) >= int((Warps - Groups) * sizeof(*rest)));
    __syncthreads();
    if (part) {
#pragma unroll
      for (int i = 0; i < Tiles * 8; i++) rest[warp - Groups][i][lane] = reinterpret_cast<const float4*>(sum)[i];
    }
    __syncthreads();
    if (part) return;
#pragma unroll
    for (int p = 0; p < Parts - 1; p++)
#pragma unroll
      for (int i = 0; i < Tiles * 8; i++) {
        const float4 v = rest[(BREAK == 15 ? 0 : p) * Groups + warp][i][lane];
        float* const s = &sum[i / 8][i / 2 % 4][i % 2 * 4];
        s[0] += v.x, s[1] += v.y, s[2] += v.z, s[3] += v.w;
      }
  }
  // Lanes l and l ^ 2 hold two rows of eight columns together, each half of both: they change halves, then each writes 16 bytes.
  const int r0 = (lane & 1) + 4 * (lane >> 4), upper = (lane >> 1) & 1, quarter = a.rows / 4;
#pragma unroll
  for (int j = 0; j < Tiles; j++) {
    const int t = tile + j, column = a.column[(t >= a.first[1]) + (t >= a.first[2])] + t * Tile + quad * 8;
    const float2 s0 = __ldg(reinterpret_cast<const float2*>(a.scale + t * Tile + quad * 8 + (lane & 2)));
    const float2 s1 = __ldg(reinterpret_cast<const float2*>(a.scale + t * Tile + quad * 8 + (lane & 2) + 4));
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float* const c = sum[j][i];
      const unsigned a0 = halves(c[0] * s0.x, c[1] * s0.y), a1 = halves(c[4] * s1.x, c[5] * s1.y);  // row r0, columns 0 1 and 4 5 of the lane's half
      const unsigned b0 = halves(c[2] * s0.x, c[3] * s0.y), b1 = halves(c[6] * s1.x, c[7] * s1.y);  // row r0 + 2
      const unsigned g0 = __shfl_xor_sync(0xffffffffu, upper ? a0 : b0, 2), g1 = __shfl_xor_sync(0xffffffffu, upper ? a1 : b1, 2);
      const uint4 out = upper ? make_uint4(g0, b0, g1, b1) : make_uint4(a0, g0, a1, g1);
      const int row = row0 + 8 * i + r0 + 2 * upper, q = BREAK == 16 ? min(row / quarter, 2) : row / quarter;
      if (row < a.rows) *reinterpret_cast<uint4*>(a.y[q] + (size_t)(row - q * quarter) * a.ld + column) = out;
    }
  }
}

// The block's place among those of its form. The last block of a group has the tiles that are left, in a loop for just so many.
template <int K, int Groups>
__device__ __forceinline__ void block(const Work& a, const int live, const int tiles) {
  const int high = up(live, Groups * 32);  // blocks one below the other that have a live row
  int wide = blockIdx.x / high, group = 0;
#pragma unroll 1
  for (; group < 3; group++) {
    const int blocks = up(a.cut[group + 1] - a.cut[group], tiles);
    if (wide < blocks) break;
    wide -= blocks;
  }
  const int top = blockIdx.x % high * (Groups * 32);
  if (group == 3 || (a.last && top + Groups * 32 <= live - a.last)) return;
  const int tile = a.cut[group] + wide * tiles;
  const uint4* const x = a.x[BREAK == 13 ? 0 : group];
  switch (min(tiles, a.cut[group + 1] - tile)) {
    case 1: share<K, Groups, 1>(a, x, tile, top); break;
    case 2: share<K, Groups, 2>(a, x, tile, top); break;
    case 3: share<K, Groups, 3>(a, x, tile, top); break;
    default:
      if constexpr (Groups == Warps) share<K, Groups, 4>(a, x, tile, top);  // four tiles only where the inputs are one part
  }
}

template <int K>
__device__ __forceinline__ void look_up(const Work& a, const int live) {
  const int form = a.form[(live - 1) / Band - (BREAK == 26 && live > Band)];
  switch (form / 16) {
    case 8: block<K, 8>(a, live, form % 16); break;
    case 4: block<K, 4>(a, live, form % 16); break;
    default: block<K, 2>(a, live, form % 16);
  }
}

__global__ void __launch_bounds__(Warps * 32, 1) multiply(const __grid_constant__ Work a) {
  const int live = min(a.head->live, a.rows);
  if (live <= 0) return;
  if (a.k == 4608) look_up<4608>(a, live);  // the length of a row is known to the loops: two registers a lane less, and four tiles need them
  else look_up<1536>(a, live);
}

// Fills w.form and says how many blocks the launch has. A round of blocks costs what one of them needs; 80 blocks that find nothing to do cost Nothing (ESTIMATE: 512 clocks each and as much again
// to begin). The launch is made for the upper half of the rows its graph has room for: fewer go through a smaller graph. 0: no form fits this graph, and nothing may be launched.
int plan(Work& w) {
  constexpr int Units = 80, Nothing = 1200, Many = sizeof(Forms) / sizeof(Form), Never = 1 << 28;
  static_assert(Bands * Band == 4096);
  const bool wary = w.rows > Short && w.rows % (Warps * 32) == 0;  // of what a hot card pays for
  int blocks[Bands][Many], cost[Bands][Many], steps = w.rows / Band, grid = 0, least = Never, largest = 0;
  for (int s = 0; s < steps; s++)
    for (int f = 0; f < Many; f++) {
      const Form& form = Forms[f];
      int wide = 0;
      for (int g = 0; g < 3; g++) wide += up(w.cut[g + 1] - w.cut[g], form.tiles);
      const bool fits = w.rows % (form.groups * 32) == 0 && (!wary || form.groups == Warps);  // no block may have rows behind the graph's last
      blocks[s][f] = up((s + 1) * Band, form.groups * 32) * wide;
      cost[s][f] = fits ? up(blocks[s][f], Units) * (form.tiles * (w.k / Unit * form.groups / Warps) * form.turn + form.start) : Never;
      if (fits && blocks[s][f] > largest) largest = blocks[s][f];
    }
  auto best = [&](int s, int most) {  // the cheapest form of at most so many blocks, or -1
    int at = -1;
    for (int f = 0; f < Many; f++)
      if (cost[s][f] < Never && blocks[s][f] <= most && (at < 0 || cost[s][f] < cost[s][at])) at = f;
    return at;
  };
  for (int most = Units; most < largest + Units; most += Units) {
    int sum = 0;
    for (int s = steps / 2; s < steps && sum < Never; s++) {
      const int f = best(s, most);
      sum = f < 0 ? Never : sum + cost[s][f] + (most - blocks[s][f]) / Units * Nothing;
    }
    if (sum < least) least = sum, grid = most;
  }
  if (least == Never) return 0;
  int used = 0;
  for (int s = 0; s < steps; s++) {
    const int f = best(s, grid);
    w.form[s] = uint8_t(16 * Forms[f].groups + Forms[f].tiles);
    if (blocks[s][f] > used) used = blocks[s][f];
  }
  return used;
}
}  // namespace

extern "C" int inkling2_read_multiply(const ReadMultiply* a, cudaStream_t stream) {
  if (!a || !a->head || !a->matrix || (a->k != 4608 && a->k != 1536) || a->rows <= 0 || a->rows % 64 || a->rows > Bands * Band || a->ld % 32) return cudaErrorInvalidValue;
  uintptr_t sixteen = (uintptr_t)a->head | (uintptr_t)a->matrix;
  for (int q = 0; q < 4; q++) sixteen |= (uintptr_t)a->y[q] | (a->y[q] ? 0 : 1);
  Work w{};
  int tiles = 0;
  bool one = true;  // all of W has the same input
  for (int g = 0; g < 3; g++) {
    const int here = up(a->group[g], Tile);
    w.first[g] = tiles, w.column[g] = a->column[g] - tiles * Tile, tiles += here, w.cut[g + 1] = tiles;
    if (a->group[g] < 0 || (here && (!a->x[g] || a->column[g] % Tile || a->column[g] < 0 || a->column[g] + here * Tile > a->ld))) return cudaErrorInvalidValue;
    if (here) sixteen |= (uintptr_t)a->x[g], one &= a->x[g] == a->x[0];
    w.x[g] = reinterpret_cast<const uint4*>(a->x[g]);
  }
  if (sixteen % 16 || !tiles) return cudaErrorInvalidValue;
  if (one) w.cut[1] = w.cut[2] = tiles;
  w.head = a->head, w.code = static_cast<const uint4*>(a->matrix), w.scale = reinterpret_cast<const float*>(w.code + (size_t)tiles * (a->k / Unit) * 128);
  w.k = a->k, w.rows = a->rows, w.ld = a->ld, w.last = a->last;
  for (int q = 0; q < 4; q++) w.y[q] = a->y[q];
  const int blocks = plan(w);
  if (!blocks) return cudaErrorInvalidConfiguration;
  int most = 0, bytes = 0;  // of all forms; of those this launch may meet
  for (const Form& f : Forms) most = std::max(most, room_of(f.groups, f.tiles));
  for (int s = 0; s < w.rows / Band; s++) bytes = std::max(bytes, room_of(w.form[s] / 16, w.form[s] % 16));
  if (const cudaError_t e = cudaFuncSetAttribute(multiply, cudaFuncAttributeMaxDynamicSharedMemorySize, most)) return e;
  multiply<<<blocks, Warps * 32, bytes, stream>>>(w);
  return cudaGetLastError();
}
