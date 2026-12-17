// SPDX-License-Identifier: Apache-2.0
#include "ordered_request.h"

namespace {
template <AscendC::HardEvent Event>
__aicore__ inline void fence(AscendC::TPipe& pipe) {
  auto id = pipe.AllocEventID<Event>();
  AscendC::SetFlag<Event>(id);
  AscendC::WaitFlag<Event>(id);
  pipe.ReleaseEventID<Event>(id);
}
}  // namespace

#include "ordered_team.h"

extern "C" __global__ __aicore__ void hisparse_ordered_resolve(
    GM_ADDR logical, GM_ADDR starts, GM_ADDR states, GM_ADDR source, GM_ADDR resident, GM_ADDR hot, GM_ADDR valid_rows,
    GM_ADDR lengths, GM_ADDR write_slots, GM_ADDR request_ids, GM_ADDR tags, GM_ADDR shadow, GM_ADDR lru, GM_ADDR physical,
    GM_ADDR attention, GM_ADDR swap_host, GM_ADDR swap_device, GM_ADDR swap_counts, GM_ADDR stats,
    GM_ADDR exchange, GM_ADDR workspace, GM_ADDR tiling) {
  (void)workspace;
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIV_1_0);
  GET_TILING_DATA(t, tiling);
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, t.ubBytes);
  auto d = (Params)buffer.Get<int32_t>().GetPhyAddr();
  auto storage = buffer.Get<float>()[2 * kHeader];
  d[Logical] = reinterpret_cast<uintptr_t>(logical);
  d[Starts] = reinterpret_cast<uintptr_t>(starts);
  d[States] = reinterpret_cast<uintptr_t>(states);
  d[Source] = reinterpret_cast<uintptr_t>(source);
  d[Resident] = reinterpret_cast<uintptr_t>(resident);
  d[Hot] = reinterpret_cast<uintptr_t>(hot);
  d[ValidRows] = reinterpret_cast<uintptr_t>(valid_rows);
  d[Lengths] = reinterpret_cast<uintptr_t>(lengths);
  d[Writes] = reinterpret_cast<uintptr_t>(write_slots);
  d[RequestIds] = reinterpret_cast<uintptr_t>(request_ids);
  d[Tags] = reinterpret_cast<uintptr_t>(tags);
  d[Shadow] = reinterpret_cast<uintptr_t>(shadow);
  d[Lru] = reinterpret_cast<uintptr_t>(lru);
  d[Physical] = reinterpret_cast<uintptr_t>(physical);
  d[Attention] = reinterpret_cast<uintptr_t>(attention);
  d[SwapHost] = reinterpret_cast<uintptr_t>(swap_host);
  d[SwapDevice] = reinterpret_cast<uintptr_t>(swap_device);
  d[SwapCounts] = reinterpret_cast<uintptr_t>(swap_counts);
  d[Stats] = reinterpret_cast<uintptr_t>(stats);
  d[Rows] = t.rows;
  d[NumStates] = t.numStates;
  d[SourceCols] = t.sourceCols;
  d[ResidentCols] = t.residentCols;
  d[LogicalStride] = t.logicalStride;
  d[SourceStride] = t.sourceStride;
  d[ResidentStride] = t.residentStride;
  d[HotStride] = t.hotStride;
  d[AttentionStride] = t.attentionStride;
  d[HostRows] = t.hostRows;
  d[HotRows] = t.hotRows;
  d[AttentionBlockStride] = t.attentionBlockStride;
  d[Requests] = t.requests;
  d[Slots64] = t.slots64;
  d[HasWrites] = t.hasWrites;
  if (TILING_KEY_IS(1)) {
    d[ordered_team::Team] = t.coresPerRequest;
    d[ordered_team::Capacity] = t.capacity;
    d[ordered_team::Exchange] = reinterpret_cast<uintptr_t>(exchange);
    // Launch at most one hardware wave. Every AIV enters the same number
    // of barriers, including unused teams in the last round.
    const int blocks = AscendC::GetBlockNum();
    const int work = t.requests * t.coresPerRequest;
    for (int base = 0; base < work; base += blocks) {
      ordered_team::run(pipe, d, storage, base + AscendC::GetBlockIdx());
    }
  }
}
