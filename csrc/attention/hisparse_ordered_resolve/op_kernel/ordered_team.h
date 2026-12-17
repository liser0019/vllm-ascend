// SPDX-License-Identifier: Apache-2.0
#pragma once

// One token interval per AIV. Peer summaries are the only inter-AIV
// intermediate: no [rows, K] route or [requests, capacity] state copy in GM.
namespace ordered_team {
using Word = __ubuf__ unsigned*;
using Half = __ubuf__ uint16_t*;
using LongGM = __gm__ int64_t*;
enum Extra : int {
  Capacity = State + 1,
  Team,
  Rank,
  Exchange,
  Low,
  High,
  Count,
  OrderedPacket,
  LiveRows,
  UniqueCount
};
static_assert(UniqueCount < kHeader);
// UB offsets are in 32-bit words relative to storage, after Params.
// [0, BankA)       input selections, then column routes
// [BankA, Strong)  page tables and merge lists, then rank index,
//                  classification, LRU snapshot, peer masks and victims
// [Strong, ...)    score masks, packed prefixes, exchange and scan scratch
constexpr int MaxSlots = 16384;
constexpr int MaxWords = MaxSlots / 32;
constexpr int Packet = 8704;
constexpr int BankA = MaxSlots, BankB = BankA + 2 * Packet;
constexpr int Snapshot = 2 * MaxSlots;
constexpr int Peers = Snapshot + MaxSlots / 2;
constexpr int MissMask = Peers + 4 * (2 * MaxWords + 16);
constexpr int MissBase = MissMask + MaxWords;
constexpr int Victims = Peers;
constexpr int HitBase = Victims + MaxSlots / 2;
constexpr int PeerHit = HitBase + MaxWords;
constexpr int PeerDup = PeerHit + MaxWords;
constexpr int Scratch = PeerDup + MaxWords;
constexpr int Strong = BankB + 2 * Packet;
constexpr int SlotFlags = Strong - MaxSlots / 2;
constexpr int Tied = Strong + MaxWords;
constexpr int Prefix = Tied + MaxWords;
constexpr int Summary = Prefix + MaxWords;
constexpr int Header = 16;
constexpr int Bounds = Summary + Header + 2 * MaxWords;
constexpr int Begin = Bounds, EndCol = Begin + 8, Limit = EndCol + 8, Start = Limit + 8;
constexpr int RowValid = Start + 8, Written = RowValid + 8, RowCount = Written + 8;
constexpr int HotPages = RowCount + 8;
constexpr int PageCache = BankB;
constexpr int Marker = 1 << 14, SlotMask = Marker - 1;
constexpr int ScanTmp = HotPages + 128;
// A compact shard can keep its union in the 16 KiB gap between
// the bitmap directory and the cached Host page table.
constexpr int Union = BankA + 12288;
constexpr int UnionLimit = Snapshot - Union;
constexpr int SourceCopy = BankA + 8192;
static_assert(SourceCopy + 4096 == Union);
static_assert((ScanTmp + 128 + 2 * kHeader) * 4 <= 216 * 1024);
static_assert(Scratch + 512 <= Strong && PageCache + 16384 <= Strong);
static_assert(BankB + 8192 <= SlotFlags && Snapshot + MaxSlots / 2 <= SlotFlags);
static_assert(MissBase + MaxWords <= HitBase);

__simt_callee__ inline int prefix_sum(Local x, int value, int tid, int& total) {
  int lane = tid & 31, warp = tid >> 5;
  int n = value;
#pragma unroll
  for (int delta = 1; delta < 32; delta *= 2) {
    int v = asc_shfl_up(n, delta, 32);
    if (lane >= delta) n += v;
  }
  if (lane == 31) x[warp] = n;
  asc_syncthreads();
  if (warp == 0) {
    int w = lane < 16 ? x[lane] : 0;
#pragma unroll
    for (int delta = 1; delta < 16; delta *= 2) {
      int v = asc_shfl_up(w, delta, 32);
      if (lane >= delta) w += v;
    }
    if (lane < 16) x[lane + 1] = w;
    if (!lane) x[0] = 0;
  }
  asc_syncthreads();
  int prior = x[warp];
  total = x[16];
  asc_syncthreads();
  return n - value + prior;
}

__simt_callee__ inline int bound(Local row, int key, int lane) {
  int probe = row[lane * 64 + 63];
  int n = __popc(asc_ballot((probe >= 0) && (probe & (kTag - 1)) < key));
  if (n == 32) return kTopK;
  int i = 64 * n;
  int a = row[i + lane], b = row[i + lane + 32];
  return i + __popc(asc_ballot(a >= 0 && (a & (kTag - 1)) < key)) +
         __popc(asc_ballot(b >= 0 && (b & (kTag - 1)) < key));
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void open_request(Params d, Local x, int req) {
  int tid = threadIdx.x;
  if (tid) return;
  const int valid = smaller(int(d[Rows]), *((Global)d[ValidRows]));
  d[LiveRows] = valid;
  int first = ((Global)d[Starts])[req], end = smaller(valid, ((Global)d[Starts])[req + 1]);
  int state = ((Global)d[States])[req];
  d[First] = first;
  d[End] = end;
  d[State] =
      first >= 0 && first < end && end - first <= smaller(8, int(d[Capacity]) / kTopK) && unsigned(state) < d[NumStates]
          ? uint64_t(state)
          : uint64_t(-1);
}

// One row is already sorted. Pack it directly in the final bank,
// opposite the page tables, so indexing can skip the full bitmap scan.
// Every warp covers 32 original columns. Row prefix counts also cover
// Resident and speculative selections, neither of which enters the LRU.
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void pack(Params d, Local x, int req) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rows = int(d[End]) - int(d[First]), first = d[First], state = d[State];
  const int rank = d[Rank], team = d[Team];
  const int row = tid / 64;
  const bool writes = d[HasWrites];
  const int base = writes ? ((Global)d[Lengths])[req] - rows : 0;
  Global source = (Global)d[Source] + req * d[SourceStride];
  Global resident = (Global)d[Resident] + state * d[ResidentStride];
  if (tid < rows) {
    int r = first + tid;
    x[RowValid + tid] = ((Global)d[RequestIds])[r] == req;
    int64_t p = !writes ? -1 : (d[Slots64] ? ((LongGM)d[Writes])[r] : ((Global)d[Writes])[r]);
    x[Written + tid] = p >= 128 && p < 0x7fffffff ? int(p) : -1;
  }
  if (row < rows && !(warp & 1)) {
    int n = bound(x + row * kTopK, 1 << 20, lane);
    if (!lane) x[Limit + row] = n;
  }
  if (tid < int(d[Capacity]) / 128) {
    int page = ((Global)d[Hot])[req * d[HotStride] + tid];
    x[HotPages + tid] = page;
  }
  const int pages = (rows == 1 || rows > 4) ? BankA : BankB;

  asc_syncthreads();
  int lower = 1 << 20, upper = 0;
  for (int i = 0; i < rows; ++i) {
    int n = x[Limit + i];
    if (n > 0) {
      lower = smaller(lower, x[i * kTopK] & (kTag - 1));
      int end = (x[i * kTopK + n - 1] & (kTag - 1)) + 1;
      upper = upper > end ? upper : end;
    }
  }
  lower = lower < upper ? (lower & ~255) : 0;
  int chunk = ((upper - lower + team * 256 - 1) / (team * 256)) * 256;
  int low = smaller(upper, lower + rank * chunk), high = smaller(upper, low + chunk);
  if (row < rows) {
    int col = bound(x + row * kTopK, (warp & 1) ? high : low, lane);
    if (!lane) x[((warp & 1) ? EndCol : Begin) + row] = col;
  } else if (!(tid & 63)) {
    x[Begin + row] = x[EndCol + row] = x[Limit + row] = 0;
  }
  asc_syncthreads();
  int count = 0, padded = 0, offset = 0, lists = 0;
  for (int r = 0; r < rows; ++r) {
    int len = x[EndCol + r] - x[Begin + r];
    if (row == r) offset = padded;
    padded += (len + 3) & ~3;
    count += len;
    lists += len > 0;
  }
  const bool ordered = rows == 1 || (lists > (rows > 4 ? 4 : 1) && padded <= Packet);
  if (!tid) {
    d[Count] = count;
    d[OrderedPacket] = ordered;
    d[Low] = low;
    d[High] = high;
  }
  if (!(tid & 63)) x[Start + row] = offset;
  const int begin = x[Begin + row], end = x[EndCol + row];
  const int stop = rank == team - 1 && row < rows ? kTopK : end;
  // Nonnegative routes go straight to SFA. -1 denotes a hole.
  // Host routes start at -2-token and become -2-encodedUID after indexing.
  int refs = 0;
  const int nHost = d[HostRows], nHot = d[HotRows], srcCols = d[SourceCols], devCols = d[ResidentCols];
  x[Strong + tid] = x[Tied + tid] = 0;
  asc_syncthreads();
  for (int c = (begin & ~31) + (tid & 63); c - lane < stop; c += 64) {
    const int pos = row * kTopK + c;
    const bool live = c >= begin && c < end && x[RowValid + row];
    int raw = live ? x[pos] : -1;
    int token = raw < 0 ? -1 : raw & (kTag - 1);
    int physical = cached_lookup(x + pages + 8192, resident, devCols, token, 8192);
    bool current = writes && token >= base && token >= 0;
    if (current) {
      int delta = token - base;
      physical = delta <= row ? x[Written + delta] : -1;
    }
    int host = cached_lookup(x + pages, source, srcCols, token, 8192);
    bool take = !current && physical < 0 && unsigned(host) < unsigned(nHost);
    bool present = take || unsigned(physical) < unsigned(nHot);
    unsigned strong = asc_ballot(present && raw < kTag), tie = asc_ballot(present && raw >= kTag);
    if (!lane) {
      x[Strong + (pos >> 5)] = strong;
      x[Tied + (pos >> 5)] = tie;
    }
    if (c >= begin && c < stop) x[pos] = take ? -2 - token : (present ? physical : -1);
    refs += int(take);
    if (ordered && c >= begin && c < end) {
      int dst = (rows == 1 || rows > 4 ? BankB : BankA) + 2 * (offset + c - begin);
      x[dst] = raw >= 0 ? kKeyBase - token : 0;
      x[dst + 1] = take ? pos : -1;
    }
  }
  asc_syncthreads();
  int total = 0;
  int packed = (__popc(unsigned(x[Strong + tid])) << 16) + __popc(unsigned(x[Tied + tid]));
  x[Prefix + tid] = prefix_sum(x + ScanTmp, packed, tid, total);
  asc_syncthreads();
  if (tid < 8) x[Summary + tid] = (tid == 7 ? total : x[Prefix + (tid + 1) * 64]) - x[Prefix + tid * 64];
  for (int step = 16; step; step >>= 1) refs += asc_shfl_down(refs, step, 32);
  if (!lane) x[ScanTmp + warp] = refs;
  asc_syncthreads();
  if (!warp) {
    int sum = lane < 16 ? x[ScanTmp + lane] : 0;
    for (int step = 8; step; step >>= 1) sum += asc_shfl_down(sum, step, 32);
    if (!lane) x[Summary + 8] = sum;
  }
}

__aicore__ inline void merge(AscendC::LocalTensor<float> data, int dst, int* offsets, uint16_t* lengths, int count) {
  AscendC::MrgSortSrcList<float> lists{data[offsets[0]], data[offsets[1]], data[offsets[2]], data[offsets[3]]};
  uint32_t consumed[4]{};
  AscendC::MrgSort<float, false>(data[dst], lists, lengths, consumed, (1U << count) - 1U, 1);
  AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void merge_packet(AscendC::LocalTensor<float> data, Local x, int rows) {
  int offsets[8]{}, n = 0;
  uint16_t sizes[8]{};
  for (int row = 0; row < rows; ++row) {
    int m = x[EndCol + row] - x[Begin + row];
    if (!m) continue;
    offsets[n] = (rows > 4 ? BankB : BankA) + 2 * x[Start + row];
    sizes[n++] = m;
  }
  if (n <= 4) {
    merge(data, BankB, offsets, sizes, n);
    return;
  }
  // Avoid a singleton second run when only five inputs have live entries.
  int split = (n + 1) / 2;
  int finalOffsets[4]{}, pieces = 0, packed = 0;
  uint16_t finalLengths[4]{};
  for (int part = 0; part < 2; ++part) {
    int source[4]{}, count = 0;
    uint16_t lengths[4]{};
    int first = part ? split : 0, stop = part ? n : split;
    for (int i = first; i < stop; ++i) {
      source[i - first] = offsets[i];
      lengths[i - first] = sizes[i];
      count += sizes[i];
    }
    int dst = BankA + 2 * packed;
    merge(data, dst, source, lengths, stop - first);
    packed += (count + 3) & ~3;
    // Each hardware input has a 12-bit length. Keep new sources aligned.
    while (count > 0) {
      int take = count > 4095 ? 4092 : count;
      finalOffsets[pieces] = dst;
      finalLengths[pieces++] = take;
      count -= take;
      dst += 2 * take;
    }
  }
  merge(data, BankB, finalOffsets, finalLengths, pieces);
}

// Map Host positions to their union ID while marking exactly one producer
// per token. Unmapped, current and Resident positions retain their route.
__simt_callee__ inline int sorted_index(Params d, Local x, int tid) {
  const int low = d[Low], size = d[Count];
  auto bits = (Word)(x + BankA);
  bool compact = int(d[High]) - low <= (1 << 18);
  const int group = compact ? 5 : 8;
  auto base = (Half)(x + BankA + (compact ? 8192 : MaxSlots));
  for (int i = tid; i < (int(d[High]) - low + 31) / 32; i += kThreads) bits[i] = 0;
  // Adjacent lanes read adjacent records. Warp leaders publish the
  // deduplication masks outside both banks, including for a full packet.
  Local q = x + BankB;
  constexpr int HeadMask = ScanTmp + 32;
  constexpr int HeadRank = HeadMask + 288;
  static_assert((HeadRank + 288 + 2 * kHeader) * 4 <= 216 * 1024);
  int rounds = (size + kThreads - 1) / kThreads;
  for (int i = tid; i < rounds * kThreads; i += kThreads) {
    bool head = i < size && q[2 * i + 1] >= 0 && (!i || q[2 * i] != q[2 * i - 2]);
    unsigned mask = asc_ballot(head);
    if (!(tid & 31)) x[HeadMask + (i >> 5)] = mask;
  }
  asc_syncthreads();
  int total;
  int count = tid * 32 < size ? __popc(unsigned(x[HeadMask + tid])) : 0;
  int prefix = prefix_sum(x + ScanTmp, count, tid, total);
  if (tid * 32 < size) x[HeadRank + tid] = prefix;
  asc_syncthreads();
  for (int i = tid; i < size; i += kThreads) {
    int pos = q[2 * i + 1];
    if (pos < 0) continue;
    unsigned mask = x[HeadMask + (i >> 5)];
    bool head = (mask >> (i & 31)) & 1;
    int id = x[HeadRank + (i >> 5)] + below(mask, i) + head - 1;
    if (head) {
      int key = kKeyBase - q[2 * i] - low;
      asc_atomic_or(bits + (key >> 5), 1U << (key & 31));
      if (compact && total <= UnionLimit) x[Union + id] = key + low;
      // The large index holds one base per 256-token group. A group
      // covers at most two pages and any live writes form a suffix.
      if (!i || q[2 * i - 1] < 0 || ((kKeyBase - q[2 * i - 2] - low) >> group) != (key >> group)) {
        base[key >> group] = uint16_t(id);
      }
    }
    x[pos] = -2 - (id | (head ? Marker : 0));
  }
  asc_syncthreads();
  return total;
}

// Large or skewed intervals may exceed one hardware packet. A 512K-bit
// bank and exact word ranks cover half of the full 1M token space.
__simt_callee__ inline int bitmap_index(Params d, Local x, int tid) {
  auto bits = (Word)(x + BankA);
  auto base = (Half)(x + BankA + (d[High] - d[Low] <= (1 << 18) ? 8192 : MaxSlots));
  int low = d[Low], words = (int(d[High]) - low + 31) / 32;
  for (int i = tid; i < words; i += kThreads) bits[i] = 0;
  asc_syncthreads();
  int row = tid / 64;
  for (int col = x[Begin + row] + (tid & 63); col < x[EndCol + row]; col += 64) {
    int pos = row * kTopK + col;
    if (x[pos] >= -1) continue;
    int token = -2 - x[pos];
    int key = token - low;
    unsigned bit = 1U << (key & 31);
    if (!(asc_atomic_or(bits + (key >> 5), bit) & bit)) x[pos] -= 1 << 21;
  }
  asc_syncthreads();
  int n = (words + kThreads - 1) / kThreads;
  int start = tid * n, stop = smaller(start + n, words), pop = 0;
  for (int i = start; i < stop; ++i) pop += __popc(bits[i]);
  int total;
  int prefix = prefix_sum(x + ScanTmp, pop, tid, total);
  for (int i = start; i < stop; ++i) {
    base[i] = uint16_t(prefix);
    prefix += __popc(bits[i]);
  }
  asc_syncthreads();
  for (int col = x[Begin + row] + (tid & 63); col < x[EndCol + row]; col += 64) {
    int pos = row * kTopK + col;
    if (x[pos] >= -1) continue;
    int token = -2 - x[pos];
    int key = (token & ((1 << 21) - 1)) - low;
    int id = base[key >> 5] + below(bits[key >> 5], key);
    x[pos] = -2 - (id | (token >= (1 << 21) ? Marker : 0));
  }
  asc_syncthreads();
  return total;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void classify_team(Params d, Local x, int req) {
  int tid = threadIdx.x;
  bool ordered = d[OrderedPacket];
  int used = ordered ? sorted_index(d, x, tid) : bitmap_index(d, x, tid);
  int cap = d[Capacity], state = d[State], low = d[Low], high = d[High];
  auto flags = (__ubuf__ int16_t*)(x + SlotFlags);
  auto bits = (Word)(x + BankA);
  bool compact = high - low <= (1 << 18);
  auto base = (Half)(x + BankA + (compact ? 8192 : MaxSlots));
  Global source = (Global)d[Source] + req * d[SourceStride];
  Global shadow = (Global)d[Shadow] + state * cap, tags = (Global)d[Tags] + state * cap;
  // A reused Host page may have changed even with an identical logical ID.
  Local cached = x + (compact ? Snapshot : BankB);
  const int cacheLimit = compact ? 8192 : (ordered ? 8192 : 0);
  if (cacheLimit && d[SourceCols] <= cacheLimit) {
    for (int i = tid; i < d[SourceCols]; i += kThreads) cached[i] = source[i];
  }
  asc_syncthreads();
  const int cols = d[SourceCols];
  // Process four coalesced tiles at a time. Keep all eight GM loads
  // independent of both page translation and UID selection.
  if (compact && cols <= 8192) {
    for (int start = tid; start < cap; start += 4 * kThreads) {
      int keys[4], host[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        keys[j] = asc_ldcg(shadow + start + j * kThreads);
        host[j] = asc_ldcg(tags + start + j * kThreads);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int tok = keys[j], tag = host[j];
        unsigned page = unsigned(tok) >> 7;
        int block = page < unsigned(cols) ? cached[page] : 0;
        bool live = tag >= 128 && (tag >> 7) == block && ((tag ^ tok) & 127) == 0;
        bool current = live && tok >= low && tok < high;
        int k = current ? tok - low : 0;
        unsigned word = bits[k >> 5];
        bool hit = current && (word & (1U << (k & 31)));
        int val = live || (tag == -1 && tok == -1) ? -1 : -2;
        if (hit) val = base[k >> 5] + below(word, k);
        flags[start + j * kThreads] = int16_t(val);
      }
    }
  } else {
#pragma unroll 4
    for (int s = tid; s < cap; s += kThreads) {
      int token = asc_ldcg(shadow + s), tag = asc_ldcg(tags + s);
      int check = cached_lookup(cached, source, cols, token, cacheLimit);
      int val = tag >= 0 && tag == check ? -1 : -2;
      if (val == -1 && token >= low && token < high) {
        int k = token - low;
        unsigned b = bits[k >> 5];
        if (b & (1U << (k & 31))) {
          if (!compact && ordered) {
            val = base[k >> 8] + below(b, k);
            for (int i = (k >> 8) << 3; i < (k >> 5); ++i) val += __popc(bits[i]);
          } else {
            val = base[k >> 5] + below(b, k);
          }
        }
      }
      flags[s] = int16_t(val);
    }
  }
  asc_syncthreads();
  auto owner = x + BankA;
  for (int i = tid; i < used; i += kThreads) owner[i] = -1;
  if (!tid) {
    d[UniqueCount] = used;
    x[Summary + 10] = x[Summary + 11] = x[Summary + 12] = 0;
  }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void classify_lru(Params d, Local x) {
  int tid = threadIdx.x, used = d[UniqueCount], cap = d[Capacity];
  auto flags = (__ubuf__ int16_t*)(x + SlotFlags);
  auto snapshot = (Half)(x + Snapshot);
  auto owner = x + BankA;
  auto hits = (Word)(x + Summary + Header), dup = hits + cap / 32;
  bool invalid = false;
  if (tid < cap / 128 && unsigned(x[HotPages + tid]) >= (d[HotRows] >> 7)) asc_atomic_max(x + Summary + 12, 1);
  bool repeated = false;
  for (int r = tid; r < cap; r += kThreads) {
    int slot = int(snapshot[r]);
    // Core may reserve one extra TopK of slack, e.g. 10240 slots for
    // MTP3. Masking by cap-1 would alias valid non-power-of-two slots.
    const bool inBounds = unsigned(slot) < unsigned(cap);
    invalid |= !inBounds;
    slot = inBounds ? slot : 0;
    int id = flags[slot];
    if (id >= 0) {
      int prev = asc_atomic_max(owner + id, r);
      repeated |= prev >= 0;
    }
    snapshot[r] = uint16_t(slot | (id == -2 ? Marker : 0));
    unsigned mask = asc_ballot(id >= 0);
    if (!(tid & 31)) hits[r / 32] = mask;
  }
  if (invalid) asc_atomic_max(x + Summary + 10, 1);
  if (repeated) asc_atomic_max(x + Summary + 11, 1);
  asc_syncthreads();
  if (x[Summary + 11]) {
    for (int r = tid; r < cap; r += kThreads) {
      int id = flags[snapshot[r] & SlotMask];
      unsigned mask = asc_ballot(id >= 0 && owner[id] != r);
      if (!(tid & 31)) dup[r / 32] = mask;
    }
  } else if (tid < cap / 32) {
    dup[tid] = 0;
  }
  asc_syncthreads();
  auto miss = (Word)(x + MissMask);
  for (int i = tid; i < ((used + 511) & ~511); i += kThreads) {
    unsigned mask = asc_ballot(i < used && owner[i] < 0);
    if (!(tid & 31)) miss[i / 32] = mask;
  }
  asc_syncthreads();
  int count;
  int prefix = prefix_sum(x + ScanTmp, tid * 32 < used ? __popc(miss[tid]) : 0, tid, count);
  x[MissBase + tid] = prefix;
  asc_syncthreads();
  for (int i = tid; i < used; i += kThreads) {
    if (owner[i] < 0) owner[i] = -1 - x[MissBase + (i >> 5)] - below(miss[i >> 5], i);
  }
  if (!tid) {
    x[Summary + 9] = count;
  }
}

// Assemble a request-wide LRU without moving token lists between cores.
// A duplicate is eligible only when ordinary victims cannot cover all misses.
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void publish_team(Params d, Local x, int req) {
  const int tid = threadIdx.x, team = d[Team], rank = d[Rank];
  const int first = d[First], rows = int(d[End]) - first, state = d[State], cap = d[Capacity];
  const int words = cap / 32, stride = Header + 2 * words;
  const int shift = rows == 1 ? 9 : rows == 2 ? 8 : rows <= 4 ? 7 : 6;
  const int row = tid >> shift;
  const int mine = x[Summary + 9];
  int missing = 0, beginMiss = 0, refs = 0;
  int prior = 0, split = 0, invalid = 0;
  unsigned hits = 0, duplicates = 0;
  for (int p = 0; p < team; ++p) {
    auto s = x + Peers + p * stride;
    if (p < rank) {
      beginMiss += s[9];
      prior += s[row];
    }
    split += s[row] >> 16;
    missing += s[9];
    invalid |= s[10];
    refs += s[8];
    if (tid < words) {
      hits |= unsigned(s[Header + tid]);
      duplicates |= unsigned(s[Header + words + tid]);
    }
  }
  // Fail closed for an invalid LRU slot. All peers have joined by
  // this point and the previous Hot state has not yet been modified.
  if (invalid) {
    if (!tid) d[State] = uint64_t(-1);
    return;
  }
  auto snapshot = (Half)(x + Snapshot), victims = (Half)(x + Victims);
  Global tags = (Global)d[Tags] + state * cap;
  Global shadow = (Global)d[Shadow] + state * cap;
  auto order = (__gm__ int16_t*)d[Lru] + state * cap;
  Global src = (Global)d[SwapHost] + first * kTopK;
  Global dst = (Global)d[SwapDevice] + first * kTopK;
  int total;
  int prefix = prefix_sum(x + ScanTmp, (__popc(hits) << 16) | __popc(duplicates), tid, total);
  x[PeerHit + tid] = hits;
  x[PeerDup + tid] = duplicates;
  x[HitBase + tid] = prefix;
  asc_syncthreads();
  const int free = cap - (total >> 16);
  const int extra = missing > free ? missing - free : 0;
  const int available = free + extra;
  // A short request may have unbacked trailing Hot pages. Require
  // backing only for selected hits and the actual victim prefix.
  if (x[Summary + 12]) {
    int bad = 0;
    for (int r = tid; r < cap; r += kThreads) {
      unsigned mask = x[PeerHit + (r >> 5)];
      int evict = r - (x[HitBase + (r >> 5)] >> 16) - below(mask, r);
      int slot = snapshot[r] & SlotMask;
      if (((mask >> (r & 31)) & 1U) || evict < missing) bad |= unsigned(x[HotPages + (slot >> 7)]) >= (d[HotRows] >> 7);
    }
    if (bad) asc_atomic_max(x + Summary + 10, 1);
    asc_syncthreads();
    if (x[Summary + 10]) {
      if (!tid) d[State] = uint64_t(-1);
      return;
    }
  }
  const int segment = cap / team;
  // Limit reads to this shard's interval of the old LRU and the
  // words containing its victims. An exceptional reclaim may span both.
  if (!extra && mine) {
    int lo = 0, hi = words;
    while (lo + 1 < hi) {
      int w = (lo + hi) >> 1;
      if (32 * w - (x[HitBase + w] >> 16) <= beginMiss)
        lo = w;
      else
        hi = w;
    }
    for (int r = 32 * lo + tid; r < cap; r += kThreads) {
      int w = r >> 5;
      unsigned mask = x[PeerHit + w];
      int index = r - (x[HitBase + w] >> 16) - below(mask, r);
      if (index >= beginMiss + mine) break;
      if (index >= beginMiss && !(mask & (1U << (r & 31)))) victims[index] = snapshot[r] & SlotMask;
    }
  }
  const int from = extra ? 0 : rank * segment;
  const int until = extra ? cap : from + segment;
  for (int r = from + tid; r < until; r += kThreads) {
    int w = r >> 5;
    unsigned flag = 1U << (r & 31);
    unsigned mask = x[PeerHit + w];
    int h = (x[HitBase + w] >> 16) + below(mask, r);
    int reclaimed = 0;
    bool recycle = false;
    if (extra) {
      unsigned dup = x[PeerDup + w];
      int priorDup = (x[HitBase + w] & 65535) + below(dup, r);
      recycle = (dup & flag) && priorDup < extra;
      reclaimed = smaller(priorDup, extra);
    }
    int entry = snapshot[r];
    int slot = entry & SlotMask;
    bool victim = !(mask & flag) || recycle;
    int index = recycle ? free + reclaimed : r - h;
    if (extra && victim && index >= beginMiss && index < beginMiss + mine) victims[index] = uint16_t(slot);
    if (!extra || (r >= rank * segment && r < (rank + 1) * segment)) {
      int out = available + h - reclaimed;
      if (victim) {
        out = index < missing ? available - missing + index : index - missing;
        if (index >= missing && (entry & Marker)) {
          asc_stcg(shadow + slot, int32_t{-1});
          asc_stcg(tags + slot, int32_t{-1});
        }
      }
      asc_stcg(order + out, int16_t(slot));
    }
  }
  if (!rank && !tid) {
    auto stats = (LongGM)d[Stats];
    asc_atomic_add(stats, int64_t(refs) - missing);
    asc_atomic_add(stats + 1, int64_t(missing));
  }
  if (rank == 0 && tid < rows) {
    int left = missing - tid * kTopK;
    int n = left > 0 ? smaller(kTopK, left) : 0;
    ((Global)d[SwapCounts])[first + tid] = n;
  }
  for (int i = missing + rank * kThreads + tid; i < rows * kTopK; i += team * kThreads) {
    asc_stcg(src + i, int32_t{-1});
    asc_stcg(dst + i, int32_t{-1});
  }
  asc_syncthreads();
  int used = d[UniqueCount];
  bool localUnion = d[OrderedPacket] && d[High] - d[Low] <= (1 << 18) && used <= UnionLimit;
  auto owner = x + BankA;
  Global source = (Global)d[Source] + req * d[SourceStride];
  const int columns = d[SourceCols];
  if (localUnion) {
    for (int i = tid; i < used; i += kThreads) {
      int a = owner[i];
      int j = beginMiss - 1 - a;
      int slot = a < 0 ? victims[j] : snapshot[a] & SlotMask;
      int value = mapped(x + HotPages, slot, 0);
      owner[i] = value;
      if (a < 0) {
        int token = x[Union + i];
        int host = cached_lookup(x + SourceCopy, source, columns, token, 4096);
        asc_stcg(shadow + slot, token);
        asc_stcg(tags + slot, host);
        asc_stcg(src + j, host);
        asc_stcg(dst + j, value);
      }
    }
    asc_syncthreads();
  }
  if (row >= rows) return;
  int begin = x[Begin + row], end = rank == team - 1 ? kTopK : x[EndCol + row];
  Global logical = (Global)d[Logical] + (first + row) * d[LogicalStride];
  Global physical = (Global)d[Physical] + (first + row) * kTopK;
  Global attention = (Global)d[Attention] + (first + row) * d[AttentionStride];
  int blockStride = d[AttentionBlockStride];
  int bias = prior - x[Prefix + row * 64];
  for (int col = begin + (tid & ((1 << shift) - 1)); col < end; col += 1 << shift) {
    int i = row * kTopK + col;
    int value = x[i];
    if (localUnion && value < -1) {
      value = owner[(-2 - value) & SlotMask];
    } else if (value < -1) {
      int u = -2 - value;
      int assignment = owner[u & SlotMask];
      int j = beginMiss - 1 - assignment;
      int slot = assignment < 0 ? victims[j] : snapshot[assignment] & SlotMask;
      value = mapped(x + HotPages, slot, 0);
      if (assignment < 0 && (u & Marker)) {
        int token = logical[col] & (kTag - 1);
        int host = lookup(source, d[SourceCols], token);
        asc_stcg(shadow + slot, token);
        asc_stcg(tags + slot, host);
        asc_stcg(src + j, host);
        asc_stcg(dst + j, value);
      }
      if (unsigned(value) >= d[HotRows]) value = -1;
    }
    int tile = i >> 5;
    int p = bias + x[Prefix + tile];
    unsigned strong = x[Strong + tile], tie = x[Tied + tile];
    int gt = (p >> 16) + below(strong, col), eq = (p & 65535) + below(tie, col);
    int dest = value < 0 ? kTopK - 1 - col + gt + eq : ((tie >> (col & 31)) & 1U ? split + eq : gt);
    int packed = value < 0 ? -1 : (value >> 7) * blockStride + (value & 127);
    asc_stcg(physical + col, value);
    asc_stcg(attention + dest, packed);
  }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void clear_inactive(Params d, int req) {
  const int rank = d[Rank], team = d[Team];
  const int rows = d[Rows];
  int from = smaller(rows, int(*((Global)d[ValidRows])));
  if (from < 0) from = 0;
  if (int(d[State]) < 0 && int(d[First]) >= 0) {
    for (int r = int(d[First]) + rank; r < int(d[End]); r += team) {
      clear_rows(d, r, r + 1);
    }
  }
  for (int r = from + req * team + rank; r < rows; r += int(d[Requests]) * team) {
    clear_rows(d, r, r + 1);
  }
}

__aicore__ inline void stage_pages(AscendC::LocalTensor<int32_t> dst, Global table, int columns) {
  AscendC::GlobalTensor<int32_t> src;
  src.SetGlobalBuffer(table);
  if ((columns & 7) == 0) {
    AscendC::DataCopy(dst, src, columns);
  } else {
    AscendC::DataCopyExtParams params{1, uint32_t(columns * sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    AscendC::DataCopyPad(dst, src, params, pad);
  }
}

__aicore__ inline void run(AscendC::TPipe& pipe, Params d, AscendC::LocalTensor<float> storage, int block) {
  auto x = (Local)storage.GetPhyAddr();
  const int team = d[Team], rank = block % team, req = block / team;
  d[Rank] = rank;
  fence<AscendC::HardEvent::S_V>(pipe);
  // Unassigned teams join the barrier without reading request data.
  const bool active = req < int(d[Requests]);
  if (active) asc_vf_call<open_request>(dim3(32), d, x, req);
  fence<AscendC::HardEvent::V_S>(pipe);
  const bool valid = active && int(d[State]) >= 0;
  const int words = Header + 2 * (int(d[Capacity]) / 32);
  AscendC::GlobalTensor<int32_t> exchange;
  auto mem = storage.ReinterpretCast<int32_t>();
  if (valid) {
    // Disjoint request summaries let the next round start while peers
    // finish reading this round. Only the local UB is reused.
    exchange.SetGlobalBuffer((Global)d[Exchange] + req * team * words);
    const int first = int(d[First]), rows = int(d[End]) - first;
    AscendC::GlobalTensor<int32_t> q;
    q.SetGlobalBuffer((Global)d[Logical] + first * d[LogicalStride]);
    if (d[LogicalStride] == kTopK)
      AscendC::DataCopy(mem, q, rows * kTopK);
    else
      for (int r = 0; r < rows; ++r) AscendC::DataCopy(mem[r * kTopK], q[r * d[LogicalStride]], kTopK);
    const int pages = (rows == 1 || rows > 4) ? BankA : BankB;
    if (d[SourceCols] <= 8192) stage_pages(mem[pages], (Global)d[Source] + req * d[SourceStride], d[SourceCols]);
    if (d[ResidentCols] <= 8192)
      stage_pages(mem[pages + 8192], (Global)d[Resident] + d[State] * d[ResidentStride], d[ResidentCols]);
    fence<AscendC::HardEvent::MTE2_V>(pipe);
    asc_vf_call<pack>(dim3(kThreads), d, x, req);
    fence<AscendC::HardEvent::V_S>(pipe);
    if (rows > 1 && d[OrderedPacket]) merge_packet(storage, x, rows);
    AscendC::GlobalTensor<int16_t> lru;
    lru.SetGlobalBuffer((__gm__ int16_t*)d[Lru] + d[State] * d[Capacity]);
    asc_vf_call<classify_team>(dim3(kThreads), d, x, req);
    fence<AscendC::HardEvent::V_MTE2>(pipe);
    AscendC::DataCopy(mem[Snapshot].ReinterpretCast<int16_t>(), lru, int(d[Capacity]));
    fence<AscendC::HardEvent::MTE2_V>(pipe);
    fence<AscendC::HardEvent::V_S>(pipe);
    if (d[OrderedPacket] && d[High] - d[Low] <= (1 << 18) && d[UniqueCount] <= UnionLimit && d[SourceCols] <= 4096)
      stage_pages(mem[SourceCopy], (Global)d[Source] + req * d[SourceStride], d[SourceCols]);
    asc_vf_call<classify_lru>(dim3(kThreads), d, x);
    fence<AscendC::HardEvent::V_MTE3>(pipe);
    AscendC::DataCopy(exchange[rank * words], mem[Summary], words);
    fence<AscendC::HardEvent::MTE3_S>(pipe);
  }
  // Even padded requests must reach the same grid-wide rendezvous.
  AscendC::SyncAll<true>();
  if (valid) {
    AscendC::DataCopy(mem[Peers], exchange, words * team);
    fence<AscendC::HardEvent::MTE2_V>(pipe);
    asc_vf_call<publish_team>(dim3(kThreads), d, x, req);
  }
  fence<AscendC::HardEvent::V_S>(pipe);
  if (active && (int(d[State]) < 0 || int(d[LiveRows]) < int(d[Rows]))) {
    asc_vf_call<clear_inactive>(dim3(kThreads), d, req);
    fence<AscendC::HardEvent::V_S>(pipe);
  }
}
}  // namespace ordered_team
