// SPDX-License-Identifier: Apache-2.0
// Request descriptor and page translation shared by the vector and SIMT stages.
#pragma once

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace {
constexpr int kThreads = 512;
constexpr int kTopK = 2048;
constexpr int kTag = 1 << 30;
constexpr int kKeyBase = 0x40000000;
constexpr int kHeader = 64;  // Parameter area, measured in 64-bit entries.

enum Field {
  Logical,
  Starts,
  States,
  Source,
  Resident,
  Hot,
  ValidRows,
  Lengths,
  Writes,
  RequestIds,
  Tags,
  Shadow,
  Lru,
  Physical,
  Attention,
  SwapHost,
  SwapDevice,
  SwapCounts,
  Stats,
  Rows,
  NumStates,
  SourceCols,
  ResidentCols,
  LogicalStride,
  SourceStride,
  ResidentStride,
  HotStride,
  AttentionStride,
  HostRows,
  HotRows,
  AttentionBlockStride,
  Requests,
  Slots64,
  HasWrites,
  First,
  End,
  State
};

using Params = __ubuf__ uint64_t*;
using Local = __ubuf__ int*;
using Global = __gm__ int*;

__simt_callee__ inline int smaller(int a, int b) { return a < b ? a : b; }

__simt_callee__ inline int lookup(Global pages, int cols, int token, int minPage = 1) {
  const unsigned col = unsigned(token) >> 7;
  const int block = col < unsigned(cols) ? pages[col] : -1;
  return block >= minPage && block <= 0xffffff ? (block << 7) + (token & 127) : -1;
}

__simt_callee__ inline int mapped(Local pages, int token, int minimum) {
  if (token < 0) return -1;
  const int block = pages[token >> 7];
  return block >= minimum && block <= 0xffffff ? (block << 7) + (token & 127) : -1;
}

__simt_callee__ inline int cached_lookup(Local pages, Global backing, int columns, int token, int capacity) {
  if (unsigned(token) >> 7 >= unsigned(columns)) return -1;
  if (columns <= capacity) return mapped(pages, token, 1);
  return lookup(backing, columns, token);
}

__simt_callee__ inline int below(unsigned mask, int i) { return __popc(mask & ((1U << (i & 31)) - 1)); }

__simt_callee__ inline void clear_rows(Params d, int first, int end) {
  for (int row = first; row < end; ++row) {
    if (threadIdx.x == 0) ((Global)d[SwapCounts])[row] = 0;
    for (int col = threadIdx.x; col < kTopK; col += kThreads) {
      const int offset = row * kTopK + col;
      ((Global)d[SwapHost])[offset] = -1;
      ((Global)d[SwapDevice])[offset] = -1;
      ((Global)d[Physical])[offset] = -1;
      ((Global)d[Attention])[row * d[AttentionStride] + col] = -1;
    }
  }
}

}  // namespace
