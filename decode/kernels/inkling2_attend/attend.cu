// SPDX-License-Identifier: Apache-2.0
// The attention of a round's rows on one card, in one launch (D3 of models/inkling2/DESIGN.md): the short convolutions of K and V, clip and norm, the new keys
// into the conversation's memory, the scores with position bias and sink, the softmax, the sum of V, the gate. One program for local and global layers.
//
// common.cuh has sizes, memory and what becomes of the new rows, keys.cuh the rest of a block's work, far.cuh that of a global layer whose keys and values lie in 8 bits.
// One block a compute unit, each with a part of the keys. A
// block leaves for every query the weighted mean of V over its keys and the sum of the weights; then the blocks put the parts together, always in the order of
// the splits, so that a round gives the same bits every time. A part that has not arrived shows by itself (ink::Empty): no fence, no counter.
//
// The scores come out of tensor-core steps alone: 128 inner numbers of q . k, 16 of the position bias (its bank at the key's distance stands where K stands), one
// that puts out keys the row must not see. All eight rows of such a product must have the same distance to a key, so they are the six heads of one position and
// two idle rows. Clip, tau, 1 / sqrt(128) and log2(e) are folded into q and r before, so a sum is the exponent of two.
//
// After `decode_attention2.py` of the Apache-2.0 server that CREDITS.md names, at 2e4c060: keys split over blocks, one owner of the new keys, short loops.
#include "keys.cuh"
#if KV8
#include "far.cuh"
#endif

namespace {
__global__ void prepare(const __grid_constant__ inkling2_attend_weights w, Table* table) {
  const int n = blockIdx.x * 256 + threadIdx.x;
  if (n < ink::Reach * ink::Rel) table->rel[n / ink::Rel][n % ink::Rel] = __float2half_rn(w.rel_proj[(n % ink::Rel) * ink::Reach + n / ink::Rel]);
  if (n < ink::HeadsCard * Head) table->q_scale[n / Head][n % Head] = w.q_scale[n];
  if (n < ink::HeadsCard * ink::Rel) table->r_scale[n / ink::Rel][n % ink::Rel] = w.r_scale[n];
  if (n < ink::Taps * Side)
    for (int kind = 0; kind < 2; ++kind) table->taps[kind][n / Side][n % Side] = (kind ? w.v_taps : w.k_taps)[n] + (n < Side ? 1.f : 0.f);
}

bool at_multiple(const void* p, int n) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; }
}  // namespace

extern "C" int inkling2_attend_kv_bits() { return KV8 ? 8 : 16; }
extern "C" int64_t inkling2_attend_table_bytes() { return sizeof(Table); }
extern "C" int64_t inkling2_attend_room_bytes() { return sizeof(Room); }

extern "C" int inkling2_attend_prepare(const inkling2_attend_weights* w, void* table, cudaStream_t stream) {
  if (!w || !at_multiple(w->q_scale, 4) || !at_multiple(w->r_scale, 4) || !at_multiple(w->rel_proj, 4) || !at_multiple(w->k_taps, 4) || !at_multiple(w->v_taps, 4) ||
      !at_multiple(table, 128))
    return cudaErrorInvalidValue;
  prepare<<<(ink::Reach * ink::Rel + 255) / 256, 256, 0, stream>>>(*w, static_cast<Table*>(table));
  return cudaGetLastError();
}

extern "C" int inkling2_attend(const inkling2_attend_args* p, cudaStream_t stream) {
  if (!p || !at_multiple(p->wide, 16) || !at_multiple(p->round, 16) || !at_multiple(p->kv, 16) || !at_multiple(p->history, 16) || !at_multiple(p->table, 128) ||
      !at_multiple(p->out, 16) || !at_multiple(p->room, 128) || !at_multiple(p->status, 4) || p->kv_step < 0 || p->kv_step % 16 || p->history_step < 0 ||
      p->history_step % 16 || p->limit <= 0)
    return cudaErrorInvalidValue;
  const bool far = p->places != ink::Ring;
  if (far && (p->places < 4096 || p->places % 4096)) return cudaErrorInvalidValue;
  Args a{};
  a.wide = static_cast<const half*>(p->wide), a.round = static_cast<ink::Round*>(p->round);
  a.kv = static_cast<half*>(p->kv), a.history = static_cast<half*>(p->history), a.table = static_cast<const Table*>(p->table);
  a.out = static_cast<half*>(p->out), a.room = static_cast<Room*>(p->room), a.status = p->status;
  a.kv_step = p->kv_step, a.history_step = p->history_step, a.limit = p->limit, a.places = p->places;
  a.far = far, a.splits = far ? FarSplits : NearSplits, a.reach = far ? 1 << 30 : ink::Reach - 1;
  // Scores times tau reach 2^130 at the very worst in a long conversation; those of a local layer stay below 2^93.
  a.down = far ? 30.f : 0.f, a.lowered = far ? 0xcf80u : 0u;
  a.rehearse = !p->plain;
#if KV8
  if (far) far_keys::attend<<<ink::KeyHeadsCard * far_keys::Splits, far_keys::Threads, 0, stream>>>(a);
  else
#endif
    attend<<<ink::KeyHeadsCard * a.splits, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}
