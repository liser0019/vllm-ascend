# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-resident planning for ordered HiSparse decode."""

import torch

_TOPK = 2048
_MAX_TOKEN = 1 << 20


def supports_ordered_plan(runtime, config, topk: int) -> bool:
    """Match the limits of the paged Ascend 950 resolver without resizing Core's cache."""
    from vllm_ascend.device.device_config import is_950

    return (
        is_950()
        and config.parallel_config.prefill_context_parallel_size == 1
        and config.parallel_config.decode_context_parallel_size == 1
        and config.cache_config.block_size == 128
        and config.model_config.dtype == torch.bfloat16
        and config.model_config.max_model_len <= _MAX_TOKEN
        and topk == _TOPK
        and _TOPK <= runtime.max_union_rows <= runtime.region_stride <= 16384
        and runtime.max_union_rows % _TOPK == 0
        and runtime.region_stride >= 4096
        and runtime.region_stride % _TOPK == 0
    )


class OrderedPlan:
    """One logical shadow per physical Hot table, shared by all layers in the group."""

    def __init__(self, requests: int, capacity: int, device: torch.device):
        self.shadow = torch.full((requests, capacity), -1, dtype=torch.int32, device=device)
        self.cores = int(torch.npu.get_device_properties(device).vector_core_num)
        # The summary stays live for the lifetime of the group's ACL graphs.
        # It has no step-to-step state. A copy stream serializes the writers.
        team_blocks = max(requests * 2, min(requests * 4, self.cores))
        words_per_block = 16 + 2 * (capacity // 32)
        self.exchange = torch.empty(team_blocks * words_per_block, dtype=torch.int32, device=device)
        self.native = torch.ops._C_ascend.hisparse_ordered_resolve

    def team_for(self, requests: int) -> int | None:
        """Prefer four AIVs in one wave, then two per request across bounded rounds."""
        if requests <= 0:
            return None
        return 4 if requests * 4 <= self.cores else 2

    def resolve(self, args, attention_stride, starts, lengths, slots, team: int):
        requests = min(starts.numel() - 1, self.shadow.size(0), args["global_indices"].shape[0])
        if (
            requests <= 0
            or args["source_block_size"] != 128
            or args["resident_block_size"] != 128
            or args["hot_cache"].size(1) != 128
            or args["global_indices"].shape[1] != _TOPK
            or args["resident_block_table"].size(0) < self.shadow.size(0)
            or args["source_block_table"].size(0) < requests
            or args["request_state_indices"].numel() < requests
            or args["device_global_indices"].shape != self.shadow.shape
            or args["valid_counts"] is not None
            or starts.dtype != torch.int32
            or not starts.is_contiguous()
        ):
            raise ValueError("Ordered HiSparse requires 128-token pages, contiguous int32 offsets and 2048 columns")
        if (
            lengths.numel() < requests
            or slots.numel() < args["global_indices"].size(0)
            or lengths.dtype != torch.int32
            or slots.dtype not in (torch.int32, torch.int64)
            or any(t.device != starts.device or t.ndim != 1 or not t.is_contiguous() for t in (lengths, slots))
        ):
            raise ValueError("Expected live int32 lengths and contiguous Resident write slots for every query")
        self.native(
            args["global_indices"],
            starts,
            args["request_state_indices"],
            args["source_block_table"],
            args["resident_block_table"],
            args["hot_block_table"],
            args["num_valid_rows"],
            lengths,
            slots,
            args["request_ids"],
            args["device_global_indices"],
            self.shadow,
            args["lru_slots"],
            args["hot_indices"],
            args["attention_indices"],
            args["swap_host_physical_rows"],
            args["swap_device_physical_rows"],
            args["swap_counts"],
            args["stats"],
            args["host_cache"].size(0),
            args["hot_cache"].size(0) * 128,
            attention_stride or args["attention_block_stride"],
            requests,
            self.exchange,
            team,
        )
