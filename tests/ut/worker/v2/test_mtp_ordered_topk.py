# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from vllm_ascend.worker.v2.spec_decode.mtp import speculator as mtp


class TestMTPOrderedTopK(TestCase):
    def setUp(self):
        self.rows = torch.tensor([[0, -1, -1, -1], [2, 8, 1, 5], [0, 7, 2, 4], [0, 1, -1, -1]], dtype=torch.int32)
        self.impl = SimpleNamespace(topk_indices_buffer=self.rows, _ordered_selector=object())
        context = {"draft": SimpleNamespace(impl=self.impl)}
        self.spec = mtp.AscendMTPSpeculator.__new__(mtp.AscendMTPSpeculator)
        self.spec.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context))
        self.spec.draft_attn_layer_names = {"draft"}
        self.spec.share_mtp_topk_indices = True
        self.spec.num_speculative_steps = 3
        self.spec.last_token_indices = torch.tensor([1, 3, 0])

        def compact(slots):
            self.rows[: slots.numel()] = self.rows[slots]

        self.spec.model = SimpleNamespace(model=SimpleNamespace(compact_topk_indices=compact))

    def _prefill(self, decodes, prefills):
        metadata = {"draft": SimpleNamespace(num_decode_tokens=decodes, num_prefills=prefills)}
        self.spec._build_drafter_attn_metadata(None, metadata, {})
        self.spec.on_prefill_end(2)

    def test_native_li_to_ordered_reuse_after_compaction(self):
        bit = 1 << 30
        for decodes in (0, 3):
            with self.subTest(decodes=decodes):
                # A rejected row lies after the first request's sampled row.
                self.rows[1] = torch.tensor([2, 8, 1, 5])
                self._prefill(decodes, 1)
                self.assertEqual(
                    self.rows.tolist(),
                    [[bit + 1, 2, bit + 5, 8], [0, 1, -1, -1], [0, 7, 2, 4], [0, 1, -1, -1]],
                )

    def test_skip_sort_for_native_plans_and_already_ordered_drafts(self):
        for prefills, ordered in ((0, True), (0, False), (1, False)):
            with self.subTest(prefills=prefills, ordered=ordered):
                self.impl._ordered_selector = object() if ordered else None
                row = [(1 << 30) + 1, 2, (1 << 30) + 5, 8] if ordered else [2, 8, 1, 5]
                self.rows[1] = torch.tensor(row)
                with patch.object(mtp, "_order_compacted_topk", side_effect=AssertionError("unexpected sort")):
                    self._prefill(3, prefills)
                self.assertEqual(self.rows[0].tolist(), row)
