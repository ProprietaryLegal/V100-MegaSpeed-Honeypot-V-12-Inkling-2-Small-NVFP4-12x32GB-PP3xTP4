// SPDX-License-Identifier: Apache-2.0
// The seven guesses of a block, one launch on each card of stage C. Guess s is the largest of
//   softcap(base[s + 1][v] + fold[v] . latent + fold_bias[v]) / T + noise(seed, place, v)      (T = 0: no / T, no noise),
// the rule by which the model itself chooses at that place (verdict.cu), so that the two agree as often as they can. `latent` comes out of a small recurrent step on the state
// and the token guessed before; its fixed part (hidden row, f_rnn) was multiplied beside the head. `sure` is the guess's part of the softmax over all scores.
//
// THE ROWS OF `fold` STAY. They are the same in every step, 256 numbers for each of the card's 50,256 tokens: read seven times 180 MB, 207 us on board X at best. MEASURED there, inside a whole
// block of the drafter: 620 us with one row on the way a warp, 338 with eight, 128 as it is here.
// In whole numbers of 8 bits they fit into the card's compute units: a block has one for itself, 768 tokens, two thirds of their rows in registers and one in shared memory. They are read once.
// A step is then two meetings and a small product on the tensor cores: every block makes 12 of the recurrent step's 768 numbers and hears all of them, ranks its tokens, tells all four cards the
// best one and hears what the 264 blocks of the four cards have to say. All read the same words, so all know the same token; there is no last one who decides and nothing to fetch from it.
// A word carries its number (wire.cuh), so nobody needs a fence to believe it. The words of the second meeting have two places: a block that has all of step n + 1 knows that all blocks are through with step n,
// since every block says something there. In the first meeting blocks 64 and 65 only listen, and guesses under way have no second one: so its words have a place for every step, written once a launch.
//
// A further block of a chain that lives goes on from the guesses under way, block.token[1] to block.token[first]: those steps only bring the recurrent state on. How sure the drafter is of them the host has
// from the block before, so this one says 0.
//
// `Played`: one device plays all four cards. Four launches of one block a unit would never stand on it side by side, and they wait for each other. So a block takes four parts of the work in turn
// and reads their rows again in every step; nothing else differs.
//
// After drafting/kernels/v41dk23/tokens.cu, our own: one launch for all steps.
#include "inkling2_draft.h"

#include "mma.cuh"
#include "wire.cuh"

namespace {
using namespace wire;
constexpr int Rank = 256, Steps = ink::Rows - 1, Threads = 256, Warps = Threads / 32, Batches = 3, Tokens = Threads * Batches, Parts = (ink::HeadRows + Tokens - 1) / Tokens, Units = 17;
constexpr int Raw = 3 * Rank, RawRows = 12, RawWarp = (RawRows + Warps - 1) / Warps, Pieces = Rank / 16, NoToken = 0x7fffffff;
constexpr int GivenHidden = ink::HeadOut, GivenMix = GivenHidden + Raw;
static_assert(Parts == 66 && Parts * RawRows >= Raw && GivenMix + Raw == InkDraftGiven && Units * Cards >= Parts && 2 * Parts <= Items);

struct Args {
  const InkDraft* draft;
  InkNow* now;
  const float *given, *bias, *fold_scale, *fold_bias;
  const uint4 *step, *w1, *fold;  // [768][64], [201024][32], [66 parts][8 warps][3 batches][16][32 lanes]
  ink::Block* blocks;
  Box* box[Cards];
  uint64_t* raw;  // [7][768]: a number of the recurrent step, and above it the exchange it belongs to; a place for every step
  uint32_t* status;
  int64_t limit;
  int card;
};
struct Best {
  float score;
  int32_t token;
};
struct Shared {
  uint4 third[Pieces][Threads];  // every thread's own: the row of its third token
  uint4 latent[2][Rank / 8];     // FP16; [1]: zeros
  float state[2][Rank];          // steps write one and read the other
  float total[Warps], sum[Warps], heard[Warps], sure[Steps];
  Best best[2][Warps];
  int32_t token[Steps];
  bool lost;
};

__device__ __forceinline__ uint64_t fresh(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void post(uint64_t* p, uint64_t v) { asm volatile("st.volatile.global.u64 [%0], %1;" : : "l"(p), "l"(v) : "memory"); }

__device__ __forceinline__ float dot(uint4 w, const float (&e)[8]) {
  const float2 a = floats(w.x), b = floats(w.y), c = floats(w.z), d = floats(w.w);
  return fmaf(a.x, e[0], fmaf(a.y, e[1], fmaf(b.x, e[2], fmaf(b.y, e[3], fmaf(c.x, e[4], fmaf(c.y, e[5], fmaf(d.x, e[6], d.y * e[7])))))));
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// The larger score, and the lowest token on a tie: in whatever order they are asked, the same one comes out.
__device__ __forceinline__ void rank(Best& a, const Best& b) {
  if (b.score > a.score || (b.score == a.score && b.token < a.token)) a = b;
}
__device__ __forceinline__ Best of_block(Best mine, Best (&place)[Warps]) {
#pragma unroll
  for (int apart = 16; apart; apart >>= 1) rank(mine, {swap(mine.score, apart), swap(mine.token, apart)});
  if (!(threadIdx.x & 31)) place[threadIdx.x >> 5] = mine;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < Warps; ++w) rank(mine, place[w]);
  return mine;
}
__device__ __forceinline__ float all_of(const float (&x)[Warps]) {
  float sum = 0.f;
#pragma unroll
  for (int w = 0; w < Warps; ++w) sum += x[w];
  return sum;
}

// Four numbers of 32 tokens' rows, a lane a token, times four of the latent, on the tensor cores. A byte b is the FP16 number 1 + b / 1024 with nothing but its exponent put before it.
// The exponents are put on where they are needed, in every step again: nvcc would do it once before the loop and then has twice as many numbers to keep.
__device__ __forceinline__ uint32_t opened(uint32_t row) {  // numbers 0 and 1 of the four, in bytes 0 and 2
  uint32_t r;
  asm volatile("lop3.b32 %0, %1, 0x00ff00ff, 0x3c003c00, 0xea;" : "=r"(r) : "r"(row));
  return r;
}
__device__ __forceinline__ void add(float (&c)[8], uint32_t row, uint32_t l0, uint32_t l1) { INK_MMA_COLS(c, opened(row), opened(row >> 8), l0, l1); }

template <bool Played>
__global__ void __launch_bounds__(Threads, 1) steps(const __grid_constant__ Args a) {
  extern __shared__ __align__(16) char room[];
  Shared& s = *reinterpret_cast<Shared*>(room);
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, block = blockIdx.x, blocks = gridDim.x;
  const ink::Round& head = reinterpret_cast<const ink::Round&>(a.draft->block);
  if (head.live <= 0) return;
  InkNow& now = a.now[head.slot];
  const float temperature = now.temperature;
  const uint32_t begun = wire::fresh(&a.box[a.card]->exchanges) + 1;
  const int first = a.card * ink::HeadRows, count = min(ink::HeadRows, ink::Tokens - first);
  const bool teller = block == blocks - 1;  // the last block writes down what all know; alone on its card it has nothing to do in the recurrent step
  const int under_way = head.first - (BREAK == 47 && head.first > 0);
  Patience wait{a.limit, 0};
  int token = head.token[0];

  // A lane's three tokens of a part: their rows, and what is added to their products.
  uint4 rows[Batches - 1][Pieces];
  float scale[Batches], extra[Batches], base[Batches], luck[Batches];
  auto place_of = [&](int part, int b) { return (part * Warps + warp) * Batches * 32 + b * 32 + lane; };
  auto from = [&](int part, int b) { return a.fold + size_t(((part * Warps + warp) * Batches + (BREAK == 46 && b == 2 ? 1 : b)) * Pieces) * 32 + lane; };
  auto bring = [&](int part) {
#pragma unroll
    for (int b = 0; b < Batches; ++b) scale[b] = a.fold_scale[min(place_of(part, b), count - 1)], extra[b] = BREAK == 42 ? 0.f : a.fold_bias[min(place_of(part, b), count - 1)];
#pragma unroll
    for (int b = 0; b < Batches - 1; ++b)
#pragma unroll
      for (int p = 0; p < Pieces; ++p) rows[b][p] = __ldcs(from(part, b) + p * 32);
  };
  auto bring_third = [&](int part) {
    const uint4* f = from(part, Batches - 1);
#pragma unroll 4
    for (int p = 0; p < Pieces; ++p) s.third[p][t] = __ldcs(f + p * 32);
  };
  auto before_the_product = [&](int part, int n, uint32_t seed) {
    const float* given = a.given + (n + (BREAK != 44)) * InkDraftGiven;
#pragma unroll
    for (int b = 0; b < Batches; ++b) base[b] = given[min(place_of(part, b), count - 1)], luck[b] = temperature > 0.f ? noise(seed, first + place_of(part, b)) : 0.f;
  };

  s.state[0][t] = 0.f, s.latent[1][t >> 3] = make_uint4(0, 0, 0, 0);
  if (t == 0) s.lost = false;
  if (!Played) bring(block);
  __syncthreads();

#pragma unroll 1
  for (int n = 0; n < Steps; ++n) {
    const uint32_t number = begun + n, seed = place_seed(now.seed, head.pos + 1 + n);
    const uint64_t tag = uint64_t(number) << 32;
    const int place = number & 1;
    uint64_t* raws = a.raw + (BREAK == 48 ? 0 : BREAK == 58 ? place : n) * Raw;

    // The recurrent step's 768 numbers, twelve a part.
    float e[8], x[8];
    {
      const uint4 w = a.w1[size_t(BREAK == 41 ? head.token[0] : token) * 32 + lane];
      if (!Played && n >= under_way) before_the_product(block, n, seed);
      const float2 x0 = floats(w.x), x1 = floats(w.y), x2 = floats(w.z), x3 = floats(w.w);
      x[0] = x0.x, x[1] = x0.y, x[2] = x1.x, x[3] = x1.y, x[4] = x2.x, x[5] = x2.y, x[6] = x3.x, x[7] = x3.y;
#pragma unroll
      for (int j = 0; j < 8; ++j) e[j] = BREAK == 40 ? 0.f : s.state[n & 1][lane * 8 + j];
    }
#pragma unroll 1
    for (int part = block; part < Parts; part += Played ? blocks : Parts) {
      uint4 made[RawWarp][2];
      float still[RawWarp][3];
#pragma unroll
      for (int m = 0; m < RawWarp; ++m) {
        const int i = min(part * RawRows + warp + m * Warps, Raw - 1);
        made[m][0] = a.step[i * 64 + lane], made[m][1] = a.step[i * 64 + 32 + lane];
        still[m][0] = a.given[(n + 1) * InkDraftGiven + GivenHidden + i], still[m][1] = a.given[GivenMix + i], still[m][2] = a.bias[i];
      }
#pragma unroll
      for (int m = 0; m < RawWarp; ++m) {
        const int i = part * RawRows + warp + m * Warps;
        if (i >= min(Raw, (part + 1) * RawRows)) break;
        const float sum = over_warp(dot(made[m][0], e) + dot(made[m][1], x));
        if (lane == 0) post(raws + i, tag | __float_as_uint(sum + still[m][0] + still[m][1] + still[m][2]));
      }
    }
    if (!Played && n == 0) bring_third(block);

    // All of them: the state goes on, and the latent of this step.
    float raw[3];
    bool gone = false;
    // A block that lags 13 us in every step: as it is, all is right (49, 59). Block 0 waits in vain with one place for all steps (48), a block that only listens with two in turn, too (58).
    if (((BREAK == 48 || BREAK == 49) && block == 0) || ((BREAK == 58 || BREAK == 59) && block == Raw / RawRows))
      for (const int64_t until = clock64() + 20'000; clock64() < until;) {}
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const uint64_t* p = raws + (BREAK == 43 && i < 2 ? 1 - i : i) * Rank + t;
      uint64_t w = fresh(p);
      while (uint32_t(w >> 32) != number && !(gone |= wait.over())) w = fresh(p);
      raw[i] = __uint_as_float(uint32_t(w));
    }
    if (gone) s.lost = true, wire::tell(a.status, 0xD7D20000u);
    const float open = sigmoid(raw[0]);
    s.state[~n & 1][t] = open * s.state[n & 1][t] + (1.f - open) * tanhf(raw[1]);
    const half latent = __float2half_rn(tanhf(raw[2]));
    reinterpret_cast<half*>(s.latent[0])[t] = latent;
    const float part_of_it = over_warp(__half2float(latent));
    if (lane == 0) s.total[warp] = part_of_it;
    __syncthreads();
    if (s.lost) break;
    if (n < under_way) {  // its exchange stays unused: all cards have met in the layers' launch since the one before
      token = head.token[1 + n];
      if (teller && t == 0) s.token[n] = token, s.sure[n] = 0.f;
      continue;
    }
    const float total = all_of(s.total);

#pragma unroll 1
    for (int part = block; part < Parts; part += Played ? blocks : Parts) {
      if (Played) bring(part), bring_third(part), before_the_product(part, n, seed);
      // Two chains of sums a batch, and never two steps of one chain close behind each other: a tensor step waits 48 clocks for the one before it in its chain.
      float c[Batches][2][8];
#pragma unroll
      for (int i = 0; i < Batches * 16; ++i) c[i / 16][i / 8 % 2][i % 8] = 0.f;
      const uint4* latents = s.latent[(lane & 19) != 0];  // lanes 0, 4, 8, 12 hold the second factor's first column, the others columns of zeros
#pragma unroll
      for (int p = 0; p < Pieces; ++p) {
        const uint4 l = latents[2 * p], m = latents[2 * p + 1], first = rows[0][p], second = rows[1][p], own = s.third[p][t];
        add(c[0][0], first.x, l.x, l.y), add(c[1][0], second.x, l.x, l.y), add(c[2][0], own.x, l.x, l.y);
        add(c[0][1], first.y, l.z, l.w), add(c[1][1], second.y, l.z, l.w), add(c[2][1], own.y, l.z, l.w);
        add(c[0][0], first.z, m.x, m.y), add(c[1][0], second.z, m.x, m.y), add(c[2][0], own.z, m.x, m.y);
        add(c[0][1], first.w, m.z, m.w), add(c[1][1], second.w, m.z, m.w), add(c[2][1], own.w, m.z, m.w);
      }
      float score[Batches];
      Best best{-INFINITY, NoToken};
#pragma unroll
      for (int b = 0; b < Batches; ++b) {
        // Lane l has row l % 4 of the first column if that is below 2, and row l % 4 + 2 for the lane two further on.
        const float other = swap(c[b][0][2] + c[b][1][2], 2), product = lane & 2 ? other : c[b][0][0] + c[b][1][0];
        const float logit = softcap(base[b] + scale[b] * 1024.f * (product - 1.125f * total) + extra[b]);
        score[b] = place_of(part, b) < count ? temperature > 0.f ? logit / temperature + luck[b] : logit : -INFINITY;
        if (score[b] > best.score) best = {score[b], first + place_of(part, b)};
      }
      best = of_block(best, s.best[0]);
      if (t < Cards) wire::post(&a.box[t]->word[place][a.card][part], make_ulonglong2(tag | __float_as_uint(best.score), tag | uint32_t(best.token)));
      float sum = 0.f;
#pragma unroll
      for (int b = 0; b < Batches; ++b)
        if (best.token != NoToken) sum += expf(score[b] - best.score);
      sum = over_warp(sum);
      if (lane == 0) s.sum[warp] = sum;
      __syncthreads();
      if (t < Cards) wire::post(&a.box[t]->word[place][a.card][Parts + part], make_ulonglong2(tag | __float_as_uint(all_of(s.sum)), tag));
    }

    // What the blocks of all four cards have to say.
    Best all{-INFINITY, NoToken};
    float heard[2] = {-INFINITY, -INFINITY};
    uint32_t missing = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int i = t + k * Threads, c = i / Parts;
      if (i >= Parts * (Cards - (BREAK == 45))) break;
      const ulonglong2* p = &a.box[a.card]->word[place][c][i - c * Parts];
      ulonglong2 w = wire::fresh(p);
      while (uint32_t(w.x >> 32) != number || uint32_t(w.y >> 32) != number) {
        if (wait.over()) {
          missing |= 1u << c;
          break;
        }
        w = wire::fresh(p);
      }
      heard[k] = __uint_as_float(uint32_t(w.x));
      rank(all, {heard[k], int32_t(uint32_t(w.y))});
    }
    if (missing) s.lost = true, wire::tell(a.status, 0xD7D00000u | missing);
    all = of_block(all, s.best[1]);
    if (s.lost) break;
    if (all.token == NoToken) {
      if (t == 0) wire::tell(a.status, 0xD7D10000u), s.lost = true;
      break;
    }
    token = all.token;
    if (!teller) continue;
    float sure = 0.f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int i = t + k * Threads, c = i / Parts;
      if (i >= Parts * (Cards - (BREAK == 45))) break;
      const ulonglong2* p = &a.box[a.card]->word[place][c][Parts + i - c * Parts];
      ulonglong2 w = wire::fresh(p);
      while (uint32_t(w.x >> 32) != number && !wait.over()) w = wire::fresh(p);  // it follows a word that has come
      if (heard[k] > -INFINITY) sure += __uint_as_float(uint32_t(w.x)) * expf(heard[k] - all.score);
    }
    sure = over_warp(sure);
    if (lane == 0) s.heard[warp] = sure;
    __syncthreads();
    if (t == 0) s.token[n] = token, s.sure[n] = 1.f / all_of(s.heard);
  }

  __syncthreads();
  if (t != 0) return;
  if (s.lost) {
    wire::post(reinterpret_cast<uint32_t*>(const_cast<int32_t*>(&a.draft->block.live)), 0u);
    return;
  }
  if (!teller) return;
  ink::Block out{};
  out.chain = head.chain, out.slot = head.slot, out.pos = head.pos, out.count = Steps;
#pragma unroll
  for (int i = 0; i < Steps; ++i) out.token[i] = now.guess[i] = s.token[i], out.sure[i] = s.sure[i];
  now.count = Steps;
  wire::post(&a.box[a.card]->exchanges, begun + Steps - 1);  // every block has read it: all have been heard since
  if (!a.blocks) return;
  uint32_t* to = reinterpret_cast<uint32_t*>(a.blocks + head.slot);
  const uint32_t* words = reinterpret_cast<const uint32_t*>(&out);
#pragma unroll
  for (int i = 2; i < int(sizeof(out) / 4); ++i) wire::post(to + i, words[i]);
  __threadfence_system();
  post(reinterpret_cast<uint64_t*>(to), uint64_t(uint32_t(out.pos)) << 32 | out.chain);  // the flag goes last and at once, over PCIe too
}

bool even(const void* p, int n = 16) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }

template <bool Played>
int launch(const Args& a, cudaStream_t stream) {
  if (const cudaError_t e = cudaFuncSetAttribute(steps<Played>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared))) return e;  // for the present device, therefore each time
  steps<Played><<<Played ? Units : Parts, Threads, sizeof(Shared), stream>>>(a);
  return cudaGetLastError();
}
}  // namespace

extern "C" int64_t inkling2_draft_steps_room_bytes(void) { return Steps * Raw * sizeof(uint64_t); }

extern "C" int inkling2_draft_steps(const InkDraftSteps* a, cudaStream_t stream) {
  if (!a || !even(a->draft) || !even(a->now) || a->card < 0 || a->card >= Cards || !even(a->given) || !even(a->bias, 4) || !even(a->fold_scale, 4) || !even(a->fold_bias, 4) || !even(a->step) ||
      !even(a->w1) || !even(a->fold) || (a->blocks && !even(a->blocks)) || !even(a->room) || !even(a->status, 4) || a->limit <= 0)
    return cudaErrorInvalidValue;
  Args k{};
  k.draft = a->draft, k.now = a->now, k.given = a->given, k.bias = a->bias, k.fold_scale = a->fold_scale, k.fold_bias = a->fold_bias;
  k.step = static_cast<const uint4*>(a->step), k.w1 = static_cast<const uint4*>(a->w1), k.fold = static_cast<const uint4*>(a->fold);
  k.blocks = static_cast<ink::Block*>(a->blocks), k.raw = static_cast<uint64_t*>(a->room), k.status = a->status, k.limit = a->limit, k.card = a->card;
  for (int c = 0; c < Cards; ++c) {
    if (!even(a->box[c])) return cudaErrorInvalidValue;
    k.box[c] = static_cast<Box*>(a->box[c]);
  }
  return a->played ? launch<true>(k, stream) : launch<false>(k, stream);
}
