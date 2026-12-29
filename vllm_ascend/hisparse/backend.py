# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Core HiSparse backend: NPU streams, mapped Host memory and DMA."""

from __future__ import annotations

import importlib
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import logger
from vllm.v1.hisparse.backend import HiSparseBackend

from vllm_ascend.utils import get_aux_stream

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.hisparse.runtime import HiSparseIndexGroup, HiSparseRuntime
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
    from vllm_ascend.hisparse.fast_residency import FastResidencyResolver
    from vllm_ascend.hisparse.host_pool import MappedHostTensor


def initialize_worker_dma(worker) -> None:
    from vllm_ascend.hisparse.recycled_invalidate import RecycledGroupInvalidator

    if worker.is_host_writer:
        # Core stages int64 slots; the Ascend slot producer uses int32.
        staging = worker._slot_mapping_staging
        slots = worker.cache_handles[0].slot_mapping
        if staging is not None and not staging.num_tokens and slots.device.type == "npu":
            if slots.dtype == torch.int32:
                staging.slots = torch.empty(staging.slots.shape, dtype=slots.dtype, device="cpu", pin_memory=True)
    worker._ascend_recycled_invalidator = RecycledGroupInvalidator.bind(worker)


def packed_cache_row_capacity(cache: torch.Tensor) -> int:
    """Return the physical row span of a packed cache, including inter-block gaps."""
    block_stride = cache.stride(0) // cache.stride(1)
    return (cache.size(0) - 1) * block_stride + cache.size(1)


def _drop_dgi_cached_tokens(
    registry: dict[int, tuple[weakref.ref[torch.Tensor], torch.Tensor]],
    key: int,
    expected_ref: weakref.ref[torch.Tensor],
) -> None:
    current = registry.get(key)
    if current is not None and current[0] is expected_ref:
        registry.pop(key, None)


def _resolve_kv_sharing_owner_group(
    layer: Any,
    forward_context: dict[str, Any],
) -> HiSparseIndexGroup | None:
    """Return the ultimate KV-sharing owner's HiSparse index group if ``layer`` shares KV."""
    seen: set[str] = set()
    cur = layer
    owner_group = None
    while True:
        target_name = getattr(cur, "kv_sharing_target_layer_name", None)
        if not target_name or target_name in seen:
            break
        seen.add(target_name)
        target_layer = forward_context.get(target_name)
        if target_layer is None:
            break
        target_cache = getattr(target_layer, "hisparse_cache", None)
        if target_cache is not None:
            owner_group = target_cache.runtime.index_group
        cur = target_layer
    return owner_group


def _allocate_resolver_workspace(runtime: HiSparseRuntime):
    from vllm_ascend.hisparse.cache_ops import ResolverWorkspace

    group = runtime.index_group
    gather = getattr(group, "_ascend_gather_plan", False)
    use_fast = getattr(group, "_ascend_fast_residency", False) and not gather
    if use_fast:
        logger.info_once(
            "[HiSparse] Using unified A5 multi-core HisparseResolveResidency path.",
            scope="process",
        )
    candidate = getattr(group, "_ascend_cached_tokens", None) if use_fast else None
    shared = (
        candidate
        if isinstance(candidate, torch.Tensor)
        and candidate.ndim == 2
        and candidate.size(1) == runtime.hot_buffer_stride
        and candidate.device == runtime.device
        else None
    )
    return ResolverWorkspace(
        max_rows=runtime.max_swap_rows,
        hot_size=runtime.hot_buffer_stride,
        max_union_rows=runtime.max_union_rows,
        device=runtime.device,
        max_topk=group.shared_topk.device_topk_rows.shape[1],
        overlap=getattr(runtime, "_ascend_c8_cache", None) is not None,
        gather=gather,
        cached_tokens_requests=runtime.max_num_reqs if use_fast and shared is None else 0,
        cached_tokens=shared,
    )


def _bind_overlap_host_cache(runtime: HiSparseRuntime, ops: HiSparseNPUOps) -> None:
    """Only a fully bound group may publish the leader's refill plan."""
    group = runtime.index_group
    leader_ops = ops if runtime is group.leader else group.leader.cache_ops
    if runtime is not group.leader and leader_ops.overlap_host_cache is None:
        return
    cache = getattr(runtime, "_ascend_c8_cache", None)
    assert ops.workspace is not None
    if (
        cache is not None
        and ops.attention_capacity >= ops.workspace.max_topk
        and not (group.followers and cache.draft_layer)
    ):
        host = runtime.host_cache.unsqueeze(1)
        address = ops.host_mapping.address_of(host)
        ops.overlap_host_cache = torch.ops._C_ascend.hisparse_mapped_host_view(host, address)
        return
    # Bindings are leader-first. An ineligible follower disables overlap for this binding.
    leader_ops.overlap_host_cache = None


def _allocate_attention_lengths(runtime: HiSparseRuntime) -> tuple[torch.Tensor, torch.Tensor] | None:
    if runtime.kv_dtype not in (torch.int8, torch.float8_e4m3fn):
        return None
    return (
        torch.arange(runtime.max_swap_rows + 1, dtype=torch.int32, device=runtime.device),
        torch.empty((1,), dtype=torch.int32, device=runtime.device),
    )


@torch.inference_mode(False)
def prepare_hisparse_workspaces(forward_context: dict[str, Any], *, vllm_config: VllmConfig | None = None) -> None:
    """Create real next-binding storage before Worker memory profiling.

    Core fixes group geometry when loading the model. Retain one scratch owner
    per actual group, and fresh C8 lengths for each consumed binding generation.
    Core's total-consumption measurement includes these retained allocations.
    """
    from vllm.v1.worker.workspace import current_workspace_manager

    prefetch_groups: dict[torch.device, list[HiSparseIndexGroup]] = {}
    leaders = []
    hisparse_layers = [
        layer for layer in forward_context.values() if getattr(layer, "hisparse_cache", None) is not None
    ]
    group_kv_owner: dict[int, HiSparseIndexGroup] = {}
    for layer in hisparse_layers:
        runtime = layer.hisparse_cache.runtime
        group = runtime.index_group
        owner_group = _resolve_kv_sharing_owner_group(layer, forward_context)
        if (
            owner_group is not None
            and owner_group is not group
            and (id(group) not in group_kv_owner or runtime is group.leader)
        ):
            group_kv_owner[id(group)] = owner_group
    # Prepare owner groups before KV-sharing reader groups so readers reuse the
    # owner's cached_tokens tensor without allocating duplicate profiled buffers.
    hisparse_layers.sort(
        key=lambda layer: (
            id(layer.hisparse_cache.runtime.index_group) in group_kv_owner,
            layer.hisparse_cache.runtime is not layer.hisparse_cache.runtime.index_group.leader,
        )
    )
    for layer in hisparse_layers:
        cache = layer.hisparse_cache
        runtime = cache.runtime
        group = runtime.index_group
        if runtime is group.leader:
            # Re-profiling may disable FULL graphs or switch the workspace manager.
            # Restore the SyncLaunch producer in case an earlier fallback switched copy_stream.
            producer = getattr(group, "_ascend_urma_producer_stream", None)
            if producer is not None:
                group.copy_stream = producer
            group._ascend_urma_bank = None
            group._ascend_urma_profiled = False
            leaders.append(cache)
            if getattr(group.leader, "_ascend_c8_cache", None) is not None and group.followers:
                prefetch_groups.setdefault(runtime.device, []).append(group)
        workspace = getattr(group, "_ascend_profiled_resolver", None)
        if workspace is None:
            owner_group = group_kv_owner.get(id(group))
            if owner_group is not None:
                owner_ws = getattr(owner_group, "_ascend_profiled_resolver", None)
                if owner_ws is not None and getattr(owner_ws, "fast_residency_resolver", None) is None:
                    # Owner mutates shared dgi without fast_residency_resolver; disable on reader to avoid desync.
                    group._ascend_fast_residency = False
                elif (
                    getattr(group, "_ascend_fast_residency", False)
                    and not getattr(group, "_ascend_gather_plan", False)
                    and getattr(group, "_ascend_cached_tokens", None) is None
                ):
                    owner_cached = getattr(owner_group, "_ascend_cached_tokens", None)
                    if (
                        isinstance(owner_cached, torch.Tensor)
                        and owner_cached.shape == (runtime.max_num_reqs, runtime.hot_buffer_stride)
                        and owner_cached.device == runtime.device
                    ):
                        group._ascend_cached_tokens = owner_cached
            # Identity, not shape, separates groups. The manager key does not
            # retain the runtime or any Host-pool/Graph owner.
            key = ("ascend_hisparse_resolver", object())
            workspace = current_workspace_manager().get_persistent_resource(
                key, lambda runtime=runtime: _allocate_resolver_workspace(runtime)
            )
            group._ascend_profiled_resolver = workspace
            resolver = getattr(workspace, "fast_residency_resolver", None)
            if resolver is not None:
                group._ascend_cached_tokens = resolver.cached_tokens
        if not hasattr(runtime, "_ascend_profiled_cache_ops"):
            runtime._ascend_profiled_cache_ops = workspace, _allocate_attention_lengths(runtime)

    # Reserve optional banks only after all mandatory per-group storage is in place.
    if leaders and vllm_config is not None:
        from vllm_ascend.hisparse.urma_group import prepare_urma_descriptor_banks

        prepare_urma_descriptor_banks(leaders, vllm_config, current_workspace_manager())

    for device, groups in prefetch_groups.items():
        stream = get_aux_stream(device, "hisparse_prefetch")
        for group in groups:
            if getattr(group, "_ascend_urma_bank", None) is None:
                group.copy_stream = stream


def ensure_hisparse_prefetch_streams(forward_context: dict[str, Any]) -> None:
    """Re-select shared prefetch streams in capture warmup if capture aliases their pool slot."""
    if torch.npu.is_current_stream_capturing():
        return
    prefetch_groups: dict[torch.device, list[HiSparseIndexGroup]] = {}
    seen: set[int] = set()
    for layer in forward_context.values():
        cache = getattr(layer, "hisparse_cache", None)
        if cache is None:
            continue
        runtime = cache.runtime
        group = runtime.index_group
        if id(group) in seen:
            continue
        seen.add(id(group))
        if (
            getattr(group.leader, "_ascend_c8_cache", None) is not None
            and group.followers
            and getattr(group, "_ascend_urma_bank", None) is None
        ):
            prefetch_groups.setdefault(runtime.device, []).append(group)
    for device, groups in prefetch_groups.items():
        stream = get_aux_stream(device, "hisparse_prefetch", avoid_current=True)
        for group in groups:
            group.copy_stream = stream


class AscendHiSparseBackend(HiSparseBackend):
    stats_dtype = torch.int64
    # Verified for row and page D2H on the installed A5 runtime. Use this
    # conservative bound so the driver never receives an oversized batch.
    _D2H_BATCH_LIMIT = 2047

    def __init__(self) -> None:
        self._failed_dma_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._dma_restore: ContextVar[tuple[bool, MappedHostTensor | None]] = ContextVar(
            "hisparse_dma_restore", default=(False, None)
        )
        # Identity-keyed weakref registry mapping a live device_global_indices
        # tensor to its shared cached_tokens table without mutating Tensor attrs.
        self._dgi_cached_tokens: dict[int, tuple[weakref.ref[torch.Tensor], torch.Tensor]] = {}

    def _lookup_dgi_cached_tokens(self, dgi: Any) -> torch.Tensor | None:
        if not isinstance(dgi, torch.Tensor):
            return None
        entry = self._dgi_cached_tokens.get(id(dgi))
        if entry is None:
            return None
        ref, shared = entry
        if ref() is dgi and shared.shape == dgi.shape and shared.device == dgi.device:
            return shared
        return None

    def _bind_shared_cached_tokens(
        self,
        dgi: torch.Tensor,
        resolver: FastResidencyResolver,
        group: HiSparseIndexGroup,
    ) -> None:
        shared = self._lookup_dgi_cached_tokens(dgi)
        if shared is not None:
            resolver.bind_cached_tokens(shared)
            group._ascend_cached_tokens = shared
            return
        cached = resolver.cached_tokens
        if cached.shape != dgi.shape or cached.device != dgi.device:
            if dgi.device.type == "npu" and self.is_current_stream_capturing():
                return
            cached = torch.full(dgi.shape, -1, dtype=torch.int32, device=dgi.device)
            resolver.bind_cached_tokens(cached)
        dgi_id = id(dgi)
        ref = weakref.ref(dgi)
        self._dgi_cached_tokens[dgi_id] = (ref, cached)
        group._ascend_cached_tokens = cached
        weakref.finalize(dgi, _drop_dgi_cached_tokens, self._dgi_cached_tokens, dgi_id, ref)

    @contextmanager
    def host_to_device_dma(self, mapping: MappedHostTensor | None = None):
        # Core's descriptor API shares one entry point for restore and writeback.
        token = self._dma_restore.set((True, mapping))
        try:
            yield
        finally:
            self._dma_restore.reset(token)

    def check_available(self) -> None:
        from vllm.config import get_current_vllm_config_or_none

        from vllm_ascend import ascend_config
        from vllm_ascend.hisparse.cache_ops import _load_resolver
        from vllm_ascend.hisparse.host_pool import install, validate_hisparse_pd_order
        from vllm_ascend.utils import bootstrap_custom_op_env

        config = get_current_vllm_config_or_none() or ascend_config._INIT_VLLM_CONFIG
        if config is not None:
            validate_hisparse_pd_order(config)
        install()
        if not hasattr(torch.ops._C_ascend, "swap_blocks_batch"):
            # A5 disables the global custom-op selection policy. HiSparse still
            # needs its explicit DMA dependency; load the extension lazily here
            # without changing that policy for unrelated model operators.
            bootstrap_custom_op_env()
            try:
                importlib.import_module("vllm_ascend.vllm_ascend_C")
            except ImportError as error:
                raise RuntimeError("Ascend HiSparse requires the compiled Ascend DMA extension.") from error
            if not hasattr(torch.ops._C_ascend, "swap_blocks_batch"):
                raise RuntimeError("Ascend HiSparse requires the Ascend swap_blocks_batch operator.")
        _load_resolver()

    def pin_tensor(self, tensor: torch.Tensor) -> None:
        from vllm_ascend.hisparse.host_pool import MappedHostTensor

        tensor._hisparse_registration = MappedHostTensor(tensor)

    def unpin_tensor(self, tensor: torch.Tensor) -> None:
        registration = tensor._hisparse_registration
        registration.close()
        del tensor._hisparse_registration

    def create_cache_ops(self, runtime: HiSparseRuntime) -> Any:
        from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps

        group = runtime.index_group
        prepared = getattr(runtime, "_ascend_profiled_cache_ops", None)
        if runtime is group.leader:
            dgi = getattr(group, "device_global_indices", None)
            if prepared is not None:
                workspace = prepared[0]
            else:
                group._ascend_cached_tokens = self._lookup_dgi_cached_tokens(dgi)
                workspace = _allocate_resolver_workspace(runtime)
            resolver = getattr(workspace, "fast_residency_resolver", None)
            if resolver is not None:
                if isinstance(dgi, torch.Tensor) and dgi.ndim == 2:
                    self._bind_shared_cached_tokens(dgi, resolver, group)
                else:
                    group._ascend_cached_tokens = resolver.cached_tokens
        else:
            leader_ops = group.leader.cache_ops
            if not isinstance(leader_ops, HiSparseNPUOps):
                raise RuntimeError("Bind the HiSparse leader before follower caches.")
            workspace = leader_ops.workspace
        mapping = runtime.registered_host_pool._hisparse_registration
        attention_capacity = 0
        attention_block_stride = None
        attention_lengths = None
        is_c8 = runtime.kv_dtype in (torch.int8, torch.float8_e4m3fn)
        if is_c8:
            from vllm_ascend.hisparse.c8 import c8_storage_view

            # The resolver consumes virtual page rows. Attention consumes dense
            # addresses relative to its own layer view, including any HMA gaps.
            # Qualify the bound geometry once, without adding replay-time work.
            view, block, attention_block_stride, _ = c8_storage_view(runtime.hot.cache)
            attention_view, _, _, _ = c8_storage_view(runtime.hot.attention_cache)
            attention_capacity = view.shape[0]
            if block != runtime.hot.block_size or attention_capacity > attention_view.shape[0]:
                raise ValueError("HiSparse C8 resolver and Attention views have incompatible geometry")
            if runtime is not group.leader and (
                attention_capacity != group.leader.cache_ops.attention_capacity
                or attention_block_stride != group.leader.cache_ops.attention_block_stride
            ):
                raise ValueError("Shared HiSparse C8 indices require matching per-layer page geometry")
            # Decode query shapes are bounded by the resolver workspace. These
            # values describe immutable geometry, not the current valid rows.
            # Prepare them before capture and retain them with this binding;
            # a rebind gets its own table and current physical KV span.
            attention_lengths = prepared[1] if prepared is not None else _allocate_attention_lengths(runtime)
            assert attention_lengths is not None
            attention_lengths[1].fill_(attention_view.shape[0])
        elif getattr(runtime, "_ascend_compact_attention_rows", False):
            hot = runtime.hot
            view = hot.attention_cache
            attention_capacity = packed_cache_row_capacity(view)
            # Core can expose the gaps between hot blocks as extra attention rows.
            if (
                hot.cache.data_ptr() != view.data_ptr()
                or hot.cache.stride(1) != view.stride(1)
                or hot.cache.stride(0) != hot.attention_block_stride * view.stride(1)
                or packed_cache_row_capacity(hot.cache) > attention_capacity
            ):
                raise ValueError("HiSparse BF16 resolver and attention views have incompatible row mappings")
        ops = HiSparseNPUOps(
            mapping,
            workspace,
            attention_capacity=attention_capacity,
            attention_block_stride=attention_block_stride,
            attention_lengths=attention_lengths,
        )
        if is_c8:
            _bind_overlap_host_cache(runtime, ops)
        if prepared is not None:
            del runtime._ascend_profiled_cache_ops
        if getattr(ops.host_mapping, "_urma_pool", None) is not None:
            from vllm_ascend.hisparse.urma_group import bind_urma_group

            bind_urma_group(runtime, ops)
        return ops

    def validate_kv_cache_config(self, kv_cache_config: KVCacheConfig) -> None:
        from .binding import _validate_indexer_spec, get_hisparse_indexer_specs

        for spec in get_hisparse_indexer_specs(kv_cache_config).values():
            _validate_indexer_spec(spec)

    def prepare_kv_cache_views(
        self,
        kv_cache_config: KVCacheConfig,
        kv_caches: dict[str, Any],
        forward_context: dict[str, Any],
    ) -> None:
        from .binding import prepare_hisparse_cache_views

        prepare_hisparse_cache_views(kv_cache_config, kv_caches, forward_context)

    def is_current_stream_capturing(self) -> bool:
        return torch.npu.is_current_stream_capturing()

    def gather_device_rows(self, source: torch.Tensor, destination: torch.Tensor, row_ids: torch.Tensor) -> None:
        from .cache_ops import gather_resident_rows

        gather_resident_rows(source, destination, row_ids)

    def swap_blocks_batch(self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor) -> None:
        if self._failed_dma_batches:
            raise RuntimeError("HiSparse DMA submission previously failed; restart this worker.")
        limit = self._D2H_BATCH_LIMIT
        count = src.size(0)
        if count > limit and any(t.ndim != 1 or t.size(0) != count or not t.is_contiguous() for t in (src, dst, sizes)):
            raise ValueError("HiSparse DMA split requires equal-length contiguous descriptor arrays.")
        restoring, mapping = self._dma_restore.get()
        direction = 0 if restoring else 1
        try:
            if mapping is not None:
                self._restore_mapped_pages(src, dst, sizes, mapping)
                return
            submit = torch.ops._C_ascend.swap_blocks_batch
            if count <= limit:
                submit(src, dst, sizes, direction, prefer_small_async=True)
                return
            for start in range(0, count, limit):
                end = min(start + limit, count)
                # Keep every chunk on Core's current DMA stream and on the batch API.
                submit(src[start:end], dst[start:end], sizes[start:end], direction, prefer_small_async=False)
            logger.info_once("[hisparse] Oversized DMA descriptor batch submitted in bounded chunks.", scope="process")
        except BaseException:
            # Core publishes its completion only after this method returns. Retain
            # the original storage in the process-cached backend on an uncertain
            # partial submit; Core shutdown drains the stream before freeing payloads.
            self._failed_dma_batches.append((src, dst, sizes))
            raise

    def _restore_mapped_pages(
        self, src: torch.Tensor, dst: torch.Tensor, sizes: torch.Tensor, mapping: MappedHostTensor
    ) -> None:
        from memfabric_hybrid import offload

        # Followers import a device mapping. Their CPU tensors only describe the owner's offsets.
        device = mapping.device
        mapped_src = src.to(device=device, non_blocking=True) + (mapping.device_ptr - mapping.host_address)
        device_dst = dst.to(device=device, non_blocking=True)
        lengths = sizes.to(device=device, dtype=torch.int32, non_blocking=True)
        num_descriptors = src.numel()
        count = torch.full((1,), num_descriptors, dtype=torch.int32, device=device)
        result = offload.sparse_copy(mapped_src, device_dst, lengths, count, device)
        if result not in (None, 0):
            raise RuntimeError(f"MemFabric HiSparse page restore failed: {result}")


class AscendSharedHostHiSparseBackend(AscendHiSparseBackend):
    """Expose shared Host support during Core cache planning."""

    supports_shared_host_pool = True
