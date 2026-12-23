"""Reference tests for block-causal dLLM attention masks."""

from __future__ import annotations

import math
import unittest

try:
    import torch
except Exception:  # pragma: no cover - torch is optional for the pure tests
    torch = None

from sglang.srt.dllm.block_causal import (
    batch_block_causal_custom_mask,
    block_causal_custom_mask,
    block_causal_mask,
    flatten_custom_mask,
    query_blocks,
)


class TestBlockCausalMask(unittest.TestCase):
    def test_single_block_is_full_attention(self):
        mask = block_causal_mask(4, 0, 4)
        self.assertEqual(len(mask), 4)
        self.assertTrue(all(row == [True] * 4 for row in mask))

    def test_block_causal_layout_and_local_visibility(self):
        mask = block_causal_mask(4, 0, 8)
        self.assertEqual(len(mask), 8)
        # Within block zero all tokens see the whole block.
        self.assertEqual(mask[0], [True] * 4 + [False] * 4)
        self.assertEqual(mask[3], [True] * 4 + [False] * 4)
        # Block one sees block zero and itself, including later tokens in itself.
        self.assertEqual(mask[4], [True] * 8)
        self.assertEqual(mask[7], [True] * 8)

    def test_prefix_is_visible_to_real_queries(self):
        mask = block_causal_mask(4, 6, 8)
        self.assertEqual(len(mask[0]), 6 + 8)
        self.assertTrue(all(mask[0][:6]))
        self.assertEqual(mask[0][6:], [True] * 4 + [False] * 4)
        self.assertTrue(all(mask[4][:10]))
        self.assertTrue(all(mask[4][10:]))

    def test_partial_last_query_block(self):
        mask = block_causal_mask(4, 2, 6)
        self.assertEqual([b.end - b.start for b in query_blocks(6, 4)], [4, 2])
        # Query token 5 is in the partial second block and sees all query keys.
        self.assertEqual(mask[5], [True] * 8)
        # First block cannot see the partial second block.
        self.assertEqual(mask[0], [True] * 6 + [False] * 2)

    def test_dummy_queries_and_keys_do_not_leak(self):
        mask = block_causal_mask(4, 2, 8, dummy_blocks=[1])
        # A real query in block zero never sees dummy-block keys.
        self.assertEqual(mask[0][2:], [True] * 4 + [False] * 4)
        # Dummy query rows attend only to themselves.
        for q in (4, 5, 6, 7):
            expected = [False] * 10
            expected[2 + q] = True
            self.assertEqual(mask[q], expected)

    def test_flatten_and_custom_mask_order(self):
        mask = block_causal_mask(2, 1, 2)
        flattened = flatten_custom_mask([mask, mask])
        self.assertEqual(flattened, [value for row in mask for value in row] * 2)
        self.assertEqual(
            block_causal_custom_mask(2, 1, 2),
            flatten_custom_mask([mask]),
        )

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            block_causal_mask(0, 0, 1)
        with self.assertRaises(ValueError):
            block_causal_mask(2, -1, 2)
        with self.assertRaises(ValueError):
            block_causal_mask(2, 0, 2, dummy_blocks=[3])

    def test_batch_custom_mask_layout(self):
        batch = batch_block_causal_custom_mask(
            2,
            prefix_lens=[0, 1],
            query_lens=[2, 4],
            dummy_blocks_per_req=[(), (1,)],
        )
        m0 = block_causal_mask(2, 0, 2)
        m1 = block_causal_mask(2, 1, 4, dummy_blocks=[1])
        self.assertEqual(batch, flatten_custom_mask([m0, m1]))


@unittest.skipIf(torch is None, "torch is required for the reference attention test")
class TestBlockCausalAttentionReference(unittest.TestCase):
    def _attention(self, q, k, v, mask):
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        fill = torch.full_like(scores, float("-inf"))
        scores = torch.where(mask, scores, fill)
        return torch.matmul(torch.softmax(scores, dim=-1), v)

    def test_matches_manual_block_causal_attention(self):
        torch.manual_seed(0)
        block_size, prefix_len, query_len = 2, 2, 4
        dim = 3
        k = torch.randn(prefix_len + query_len, dim)
        v = torch.randn(prefix_len + query_len, dim)
        q = torch.randn(query_len, dim)
        mask = torch.tensor(
            block_causal_mask(block_size, prefix_len, query_len), dtype=torch.bool
        )
        got = self._attention(q, k, v, mask)

        # Explicitly compute each query row from its manual visible key indices.
        expected = []
        for qi in range(query_len):
            q_block = qi // block_size
            visible = list(range(prefix_len))
            for kb in range(q_block + 1):
                visible.extend(
                    range(prefix_len + kb * block_size, prefix_len + (kb + 1) * block_size)
                )
            scores = (q[qi] @ k[visible].T) / math.sqrt(dim)
            probs = torch.softmax(scores, dim=-1)
            expected.append(probs @ v[visible])
        torch.testing.assert_close(got, torch.stack(expected))


if __name__ == "__main__":
    unittest.main()
