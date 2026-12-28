# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm_ascend.hisparse.resolve_plan import build_plan_inputs


def test_decode_plan_accepts_direct_and_zero_offset_handles():
    metadata = SimpleNamespace(num_prefills=0, query_start_loc=object(), seq_lens=object())
    cache = SimpleNamespace(slot_mapping=object())
    expected = (metadata.query_start_loc, metadata.seq_lens, cache.slot_mapping)

    # vLLM 0.36 exposes slot_mapping directly without a forward view.
    assert build_plan_inputs(cache, metadata) == expected
    cache.forward = SimpleNamespace(request_offset=0, token_offset=0)
    assert build_plan_inputs(cache, metadata) == expected


@pytest.mark.parametrize(("request_offset", "token_offset"), [(1, 0), (0, 1)])
def test_decode_plan_skips_offset_microbatches(request_offset, token_offset):
    cache = SimpleNamespace(forward=SimpleNamespace(request_offset=request_offset, token_offset=token_offset))
    assert build_plan_inputs(cache, SimpleNamespace(num_prefills=0)) is None


def test_decode_plan_skips_prefill_and_pairs_optional_inputs():
    cache = SimpleNamespace(slot_mapping=None)
    metadata = SimpleNamespace(num_prefills=1, query_start_loc=object(), seq_lens=object())
    assert build_plan_inputs(cache, metadata) is None
    metadata.num_prefills = 0
    assert build_plan_inputs(cache, metadata) == (metadata.query_start_loc, None, None)
