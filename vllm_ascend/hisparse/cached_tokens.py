# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-resident fused multi-core planning for Ascend 950 HiSparse decode."""

import contextlib

import torch
from vllm.triton_utils import tl, triton

_MAX_TOPK = 2048
_MAX_HOT_SLOTS = 32768
_MAX_ROWS_PER_REQ = 8
_MAX_TOKEN = 1 << 20
_INT32_MAX = (1 << 31) - 1
_SYNC_REQ_TILE = 256
_SYNC_SLOT_TILE = 128
_SYNC_PAGE_TILE = 32


@triton.jit
def _sync_cached_tokens_kernel(
    dgi_ptr,
    cached_ptr,
    states_ptr,
    source_ptr,
    source_stride,
    num_requests,
    num_states,
    src_cols,
    hot_size,
    REQ_TILE: tl.constexpr,
    SLOT_TILE: tl.constexpr,
    PAGE_TILE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    pid_req = tl.program_id(0)
    pid_tile = tl.program_id(1)
    st = tl.load(states_ptr + pid_req)
    valid = (st >= 0) & (st < num_states)
    is_latest = valid
    if valid:
        for r_base in range(0, num_requests, REQ_TILE):
            r_offs = r_base + tl.arange(0, REQ_TILE)
            in_r = r_offs < num_requests
            other_st = tl.load(states_ptr + r_offs, mask=in_r, other=-1)
            later_dup = (r_offs > pid_req) & in_r & (other_st == st)
            is_latest = is_latest & (tl.sum(later_dup.to(tl.int32), axis=0) == 0)

    if is_latest:
        slots = pid_tile * SLOT_TILE + tl.arange(0, SLOT_TILE)
        in_slot = slots < hot_size
        row_off = st.to(tl.int64) * hot_size + slots
        tags = tl.load(dgi_ptr + row_off, mask=in_slot, other=-1)
        cur_tok = tl.load(cached_ptr + row_off, mask=in_slot, other=-1)

        has_tag = in_slot & (tags >= PAGE_SIZE)
        want_blk = tags // PAGE_SIZE
        offset = tags % PAGE_SIZE
        req_src_base = source_ptr + pid_req.to(tl.int64) * source_stride

        cur_page = cur_tok // PAGE_SIZE
        can_keep = has_tag & (cur_tok >= 0) & (cur_page < src_cols) & ((cur_tok % PAGE_SIZE) == offset)
        cur_blk = tl.load(req_src_base + cur_page, mask=can_keep, other=-1)
        keep_hit = can_keep & (cur_blk == want_blk)
        already_ok = (~has_tag & (cur_tok == -1)) | keep_hit

        if tl.sum((in_slot & ~already_ok).to(tl.int32), axis=0) > 0:
            reconstructed = tl.where(keep_hit, cur_tok, -1)
            need_search = has_tag & ~keep_hit
            if tl.sum(need_search.to(tl.int32), axis=0) > 0:
                p_base = 0
                while (p_base < src_cols) & (tl.sum(need_search.to(tl.int32), axis=0) > 0):
                    p_offs = p_base + tl.arange(0, PAGE_TILE)
                    p_valid = p_offs < src_cols
                    blks = tl.load(req_src_base + p_offs, mask=p_valid, other=-1)
                    eq = need_search[:, None] & p_valid[None, :] & (want_blk[:, None] == blks[None, :])
                    first_p = tl.min(tl.where(eq, p_offs[None, :], src_cols), axis=1)
                    any_eq = first_p < src_cols
                    reconstructed = tl.where(any_eq, first_p * PAGE_SIZE + offset, reconstructed)
                    need_search = need_search & ~any_eq
                    p_base += PAGE_TILE
            tl.store(cached_ptr + row_off, reconstructed, mask=in_slot)


def _is_contig(t, device, dtypes=(torch.int32,), *, ndim=None, shape=None, min_len=0) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.device == device
        and t.dtype in dtypes
        and t.is_contiguous()
        and (ndim is None or t.ndim == ndim)
        and (shape is None or tuple(t.shape) == shape)
        and t.numel() >= min_len
    )


def _is_row_matrix(t, device, *, rows=None, cols=None, min_rows=1, min_cols=1) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.device == device
        and t.dtype == torch.int32
        and t.ndim == 2
        and (rows is None or t.size(0) == rows)
        and (cols is None or t.size(1) == cols)
        and t.size(0) >= min_rows
        and t.size(1) >= min_cols
        and t.stride(1) == 1
        and t.stride(0) >= t.size(1)
    )


def _is_valid_counts(t, device, rows: int) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.device == device
        and t.dtype == torch.int32
        and t.stride(0) >= 1
        and (
            (t.ndim == 1 and t.size(0) >= rows)
            or (t.ndim == 2 and t.size(0) >= rows and t.size(1) == 1 and t.stride(1) == 1)
        )
    )


def supports_fast_residency(runtime, config, topk: int) -> bool:
    """Match the limits of the unified Ascend 950 fused residency-planning path.

    Assumes native A5 Lightning Indexer output (at most two ascending segments
    with trailing -1 sentinels). Effective launch limits are also bounded by
    the legacy fallback UB budget checked in ``validate_resolver_scratch``.
    """
    from vllm.v1.attention.backend import max_decode_query_len

    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.hisparse.ascend_hisparse_cache_handle import get_hot_stride

    stride = get_hot_stride(runtime)
    block_size = config.cache_config.block_size
    return (
        is_950()
        and isinstance(block_size, int)
        and not isinstance(block_size, bool)
        and 1 <= block_size <= _INT32_MAX
        and config.model_config.max_model_len <= _MAX_TOKEN
        and max_decode_query_len(config) <= _MAX_ROWS_PER_REQ
        and 1 <= topk <= _MAX_TOPK
        and topk <= stride <= _MAX_HOT_SLOTS
        and topk <= runtime.max_union_rows <= stride
    )


def build_fast_residency_inputs(cache, metadata):
    """Return decode-subbatch inputs for the A5 multi-core residency path."""
    query_start_loc = metadata.query_start_loc
    if query_start_loc is None:
        return None
    forward = getattr(cache, "forward", None)
    has_microbatch_offset = forward is not None and (forward.request_offset != 0 or forward.token_offset != 0)
    # Under PCP or non-zero microbatch offsets, slot_mapping may be cross-rank gathered
    # or step-global; resolve current tokens directly through the updated resident table.
    use_write_slots = not getattr(metadata, "pcp_partitioned", False) and not has_microbatch_offset
    seq_lens = metadata.seq_lens if use_write_slots else None
    slot_mapping = cache.slot_mapping if use_write_slots else None
    if metadata.num_prefills:
        num_decodes = metadata.num_decodes
        num_decode_tokens = metadata.num_decode_tokens
        if num_decodes <= 0 or num_decode_tokens <= 0 or query_start_loc.numel() < num_decodes + 1:
            return None
        query_start_loc = query_start_loc[: num_decodes + 1]
        if seq_lens is None or slot_mapping is None:
            seq_lens = slot_mapping = None
        elif seq_lens.numel() >= num_decodes and slot_mapping.numel() >= num_decode_tokens:
            seq_lens = seq_lens[:num_decodes]
            slot_mapping = slot_mapping[:num_decode_tokens]
        else:
            return None
    elif seq_lens is None or slot_mapping is None:
        seq_lens = slot_mapping = None
    return (query_start_loc, seq_lens, slot_mapping)


class CachedTokensState:
    """Track the logical token in each Hot slot across layers of an index group."""

    def __init__(self, requests: int, capacity: int, device: torch.device):
        self.cached_tokens = torch.full((requests, capacity), -1, dtype=torch.int32, device=device)

    def bind_shared_dgi(self, dgi: torch.Tensor) -> torch.Tensor:
        """Share `cached_tokens` across index groups that alias one `device_global_indices` table."""
        shared = getattr(dgi, "_ascend_cached_tokens", None)
        if (
            isinstance(shared, torch.Tensor)
            and shared.device == dgi.device
            and shared.shape == dgi.shape
            and shared.dtype == torch.int32
        ):
            self.cached_tokens = shared
        else:
            if self.cached_tokens.shape != dgi.shape or self.cached_tokens.device != dgi.device:
                if torch.npu.is_current_stream_capturing():
                    return self.cached_tokens
                self.cached_tokens = torch.full(dgi.shape, -1, dtype=torch.int32, device=dgi.device)
            with contextlib.suppress(AttributeError):
                dgi._ascend_cached_tokens = self.cached_tokens
        return self.cached_tokens

    def _validate_optional_outputs(
        self, args, device: torch.device, rows: int, topk: int, host_rows: int, attention_capacity: int, errors
    ) -> bool:
        attn = args.get("attention_indices")
        if attention_capacity > 0 and attn is None:
            return False
        if attn is not None and not _is_row_matrix(attn, device, rows=rows, cols=topk):
            return False
        counts = args.get("valid_counts")
        if counts is not None and not _is_valid_counts(counts, device, rows):
            return False
        sw_h, sw_d, sw_c = (
            args.get("swap_host_physical_rows"),
            args.get("swap_device_physical_rows"),
            args.get("swap_counts"),
        )
        has_sw = sw_h is not None
        if has_sw != (sw_d is not None) or has_sw != (sw_c is not None):
            return False
        if has_sw and not (
            _is_contig(sw_h, device, shape=(rows, topk))
            and _is_contig(sw_d, device, shape=(rows, topk))
            and _is_contig(sw_c, device, shape=(rows,))
        ):
            return False
        stats = args.get("stats")
        if stats is not None and not _is_contig(stats, device, (torch.int64,), shape=(2,)):
            return False
        if errors is not None and not (
            _is_contig(errors, device, ndim=2) and errors.size(0) >= rows and errors.size(1) == 8
        ):
            return False
        plan = args.get("overlap_plan")
        return plan is None or (
            attn is not None
            and attention_capacity > 0
            and topk % 8 == 0
            and host_rows <= _INT32_MAX - 1
            and _is_contig(plan, device, shape=(rows, topk + 8))
        )

    def can_resolve(
        self,
        args,
        query_start_loc,
        seq_lens,
        slot_mapping,
        attention_stride=None,
        attention_capacity: int = 0,
        errors=None,
    ) -> bool:
        """Return False so callers fall back cleanly whenever runtime inputs violate kernel constraints."""
        dev = self.cached_tokens.device
        num_states, cap = self.cached_tokens.shape
        logical, hot_cache, host_cache = args.get("global_indices"), args.get("hot_cache"), args.get("host_cache")
        resident_table = args.get("resident_block_table")
        resident_block_size = args.get("resident_block_size")
        block_size = args.get("source_block_size")
        resident_bs_ok = (
            resident_block_size == block_size if resident_table is not None else resident_block_size in (0, block_size)
        )
        if (
            not isinstance(block_size, int)
            or isinstance(block_size, bool)
            or not (1 <= block_size <= _INT32_MAX)
            or not resident_bs_ok
            or not _is_row_matrix(logical, dev)
            or not _is_contig(query_start_loc, dev, ndim=1, min_len=2)
            or args.get("miss_mask") is not None
            or not (
                isinstance(hot_cache, torch.Tensor)
                and hot_cache.device == dev
                and hot_cache.ndim >= 2
                and hot_cache.size(0) >= 1
                and hot_cache.size(1) == block_size
            )
            or not (isinstance(host_cache, torch.Tensor) and host_cache.ndim >= 1 and host_cache.size(0) >= 1)
        ):
            return False
        rows, topk = logical.shape
        if not (
            1 <= topk <= _MAX_TOPK
            and topk <= cap <= _MAX_HOT_SLOTS
            and topk <= args.get("max_union_rows", 0) <= cap
        ):
            return False
        reqs = min(query_start_loc.numel() - 1, num_states, rows)
        hot_rows = hot_cache.size(0) * block_size
        hot_pages = (cap + block_size - 1) // block_size
        stride = (args.get("attention_block_stride") if attention_stride is None else attention_stride) or block_size
        max_packed_attn = (hot_rows // block_size - 1) * stride + (block_size - 1)
        valid_rows = args.get("num_valid_rows")
        if (
            reqs <= 0
            or rows < reqs
            or rows > _INT32_MAX // topk
            or not (block_size <= hot_rows <= _INT32_MAX and block_size <= stride <= _INT32_MAX)
            or max_packed_attn > _INT32_MAX
            or (attention_capacity > 0 and max_packed_attn >= attention_capacity)
            or not _is_row_matrix(args.get("source_block_table"), dev, min_rows=reqs)
            or (resident_table is not None and not _is_row_matrix(resident_table, dev, min_rows=num_states))
            or not _is_row_matrix(args.get("hot_block_table"), dev, min_rows=reqs, min_cols=hot_pages)
            or not _is_contig(args.get("request_state_indices"), dev, ndim=1, min_len=reqs)
            or not _is_contig(args.get("request_ids"), dev, ndim=1, min_len=rows)
            or (valid_rows is not None and not (_is_contig(valid_rows, dev, min_len=1) and valid_rows.numel() == 1))
            or not _is_contig(args.get("device_global_indices"), dev, shape=(num_states, cap))
            or not _is_contig(args.get("lru_slots"), dev, (torch.int16,), shape=(num_states, cap))
            or not _is_contig(args.get("hot_indices"), dev, shape=(rows, topk))
            or not self._validate_optional_outputs(
                args, dev, rows, topk, host_cache.size(0), attention_capacity, errors
            )
            or (seq_lens is None) != (slot_mapping is None)
        ):
            return False
        return slot_mapping is None or (
            _is_contig(seq_lens, dev, ndim=1, min_len=reqs)
            and _is_contig(slot_mapping, dev, (torch.int32, torch.int64), ndim=1, min_len=rows)
        )

    def try_resolve(
        self,
        resolve,
        args,
        resolved,
        attention_stride,
        attention_capacity: int,
        errors,
        query_start_loc,
        seq_lens,
        slot_mapping,
    ) -> bool:
        dgi = args.get("device_global_indices")
        if isinstance(dgi, torch.Tensor) and dgi.ndim == 2 and dgi.device == self.cached_tokens.device:
            self.bind_shared_dgi(dgi)
        if not self.can_resolve(
            args, query_start_loc, seq_lens, slot_mapping, attention_stride, attention_capacity, errors
        ):
            return False
        cached = self.bind_shared_dgi(dgi)
        logical = args["global_indices"]
        rows = logical.size(0)
        block_size = args["source_block_size"]
        resident_table = args["resident_block_table"]
        resident_block_size = args["resident_block_size"] if resident_table is not None else 0
        requests = min(query_start_loc.numel() - 1, cached.size(0), rows)
        hot_rows = args["hot_cache"].size(0) * block_size
        eff_attn_stride = (
            args["attention_block_stride"] if attention_stride is None else attention_stride
        ) or block_size
        resolve(
            logical,
            args["hot_block_table"],
            args["request_ids"],
            args["request_state_indices"],
            args["source_block_table"],
            resident_table,
            args["num_valid_rows"],
            dgi,
            args["lru_slots"],
            args["hot_indices"],
            resolved,
            errors[:rows],
            args["attention_indices"],
            args["valid_counts"],
            args["swap_host_physical_rows"],
            args["swap_device_physical_rows"],
            args["swap_counts"],
            None,
            args["stats"],
            args["host_cache"].shape[0],
            block_size,
            block_size,
            resident_block_size,
            args["resident_null_block"],
            eff_attn_stride,
            args["max_union_rows"],
            attention_capacity,
            cached,
            query_start_loc,
            seq_lens,
            slot_mapping,
            requests,
            hot_rows,
        )
        return True

    def sync_after_fallback(self, args) -> None:
        """Deterministically synchronize `cached_tokens` in place after a fallback step."""
        dgi = args.get("device_global_indices")
        dev = self.cached_tokens.device
        cached = (
            self.bind_shared_dgi(dgi)
            if isinstance(dgi, torch.Tensor) and dgi.ndim == 2 and dgi.device == dev
            else self.cached_tokens
        )
        states, source = args.get("request_state_indices"), args.get("source_block_table")
        block_size = args.get("source_block_size")
        if (
            not isinstance(block_size, int)
            or isinstance(block_size, bool)
            or not (1 <= block_size <= _INT32_MAX)
            or not _is_contig(dgi, dev, shape=cached.shape)
            or not _is_contig(states, dev, ndim=1, min_len=1)
            or not _is_row_matrix(source, dev)
        ):
            return
        requests = min(states.numel(), source.size(0))
        num_states, hot_size = cached.shape
        grid = (requests, triton.cdiv(hot_size, _SYNC_SLOT_TILE))
        _sync_cached_tokens_kernel[grid](
            dgi,
            cached,
            states,
            source,
            source.stride(0),
            requests,
            num_states,
            source.size(1),
            hot_size,
            REQ_TILE=_SYNC_REQ_TILE,
            SLOT_TILE=_SYNC_SLOT_TILE,
            PAGE_TILE=_SYNC_PAGE_TILE,
            PAGE_SIZE=block_size,
        )
