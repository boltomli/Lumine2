"""int4 GEMM: numerics against a dequantized reference, and the shapes the trunk uses."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash import quant_int4 as q4
from sash.kernels import int4_gemm

_CUDA = torch.cuda.is_available()


def _reference(x, packed, scales, biases):
    dense = q4.dequantize_int4(packed, scales, biases, dtype=torch.bfloat16).to(x.device)
    return torch.matmul(x.float(), dense.float().t()).to(torch.bfloat16)


@unittest.skipUnless(_CUDA, "CUDA GPU required")
class Int4GemmTests(unittest.TestCase):
    def _quantized(self, rows, cols, seed=0):
        generator = torch.Generator().manual_seed(seed)
        weight = (torch.randn(rows, cols, generator=generator, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        packed, scales, biases = q4.quantize_int4(weight)
        return weight, (packed.cuda(), scales.cuda(), biases.cuda())

    def test_decode_shapes_match_the_dequantized_reference(self):
        # (M, N, K) triples the trunk actually issues in decode.
        for M, N, K in ((1, 4096, 4096), (4, 4096, 12288), (2, 24576, 4096), (4, 10240, 4096)):
            weight, (packed, scales, biases) = self._quantized(N, K)
            x = (torch.randn(M, K, dtype=torch.float32) * 0.1).to(torch.bfloat16).cuda()
            actual = int4_gemm.int4w_bf16a_gemm(x, packed, scales, biases)
            expected = _reference(x, packed, scales, biases)
            self.assertEqual(actual.shape, (M, N), (M, N, K))
            self.assertEqual(actual.dtype, torch.bfloat16)
            torch.testing.assert_close(actual.float(), expected.float(), atol=0.05, rtol=0.05)

    def test_prefill_shapes_match_the_dequantized_reference(self):
        for M, N, K in ((64, 4096, 4096), (256, 12288, 4096), (17, 8192, 4096)):
            weight, (packed, scales, biases) = self._quantized(N, K, seed=M)
            x = (torch.randn(M, K, dtype=torch.float32) * 0.1).to(torch.bfloat16).cuda()
            actual = int4_gemm.int4w_bf16a_gemm(x, packed, scales, biases)
            expected = _reference(x, packed, scales, biases)
            torch.testing.assert_close(actual.float(), expected.float(), atol=0.1, rtol=0.05)

    def test_masked_rows_and_columns(self):
        # N not a multiple of BLOCK_N and M not a power of two exercise both tails.
        M, N, K = 3, 100, 256
        _, (packed, scales, biases) = self._quantized(N, K, seed=7)
        x = (torch.randn(M, K, dtype=torch.float32) * 0.1).to(torch.bfloat16).cuda()
        actual = int4_gemm.int4w_bf16a_gemm(x, packed, scales, biases)
        expected = _reference(x, packed, scales, biases)
        torch.testing.assert_close(actual.float(), expected.float(), atol=0.05, rtol=0.05)

    def test_higher_rank_activations_keep_their_leading_dims(self):
        M, N, K = 4, 128, 128
        _, (packed, scales, biases) = self._quantized(N, K, seed=3)
        x = (torch.randn(2, M, K, dtype=torch.float32) * 0.1).to(torch.bfloat16).cuda()
        actual = int4_gemm.int4w_bf16a_gemm(x, packed, scales, biases)
        self.assertEqual(actual.shape, (2, M, N))
        expected = _reference(x.reshape(-1, K), packed, scales, biases).reshape(2, M, N)
        torch.testing.assert_close(actual.float(), expected.float(), atol=0.05, rtol=0.05)

    def test_k_multiple_of_group_but_not_of_the_wide_tile(self):
        # 192 columns: 3 quantization groups, so the kernel must fall back to BLOCK_K=64.
        M, N, K = 2, 96, 192
        _, (packed, scales, biases) = self._quantized(N, K, seed=13)
        x = (torch.randn(M, K, dtype=torch.float32) * 0.1).to(torch.bfloat16).cuda()
        actual = int4_gemm.int4w_bf16a_gemm(x, packed, scales, biases)
        expected = _reference(x, packed, scales, biases)
        torch.testing.assert_close(actual.float(), expected.float(), atol=0.05, rtol=0.05)

    def test_gather_rows_matches_a_full_matmul_on_the_selected_rows(self):
        N, K = 1000, 512
        _, (packed, scales, biases) = self._quantized(N, K, seed=11)
        ids = torch.tensor([900, 7, 42, 999, 7], device="cuda", dtype=torch.long)
        sub_packed, sub_scales, sub_biases = int4_gemm.gather_int4_rows(packed, scales, biases, ids)
        self.assertEqual(tuple(sub_packed.shape), (ids.numel(), K // 8))
        x = (torch.randn(2, K, dtype=torch.float32) * 0.1).to(torch.bfloat16).cuda()
        gathered = int4_gemm.int4w_bf16a_gemm(x, sub_packed, sub_scales, sub_biases)
        full = int4_gemm.int4w_bf16a_gemm(x, packed, scales, biases)
        torch.testing.assert_close(gathered, full.index_select(1, ids), atol=0.0, rtol=0.0)

    def test_rejects_mismatched_shapes(self):
        N, K = 64, 128
        _, (packed, scales, biases) = self._quantized(N, K)
        x = torch.zeros(1, K, dtype=torch.bfloat16, device="cuda")
        with self.assertRaises(ValueError):
            int4_gemm.int4w_bf16a_gemm(x, packed, scales[:, :1], biases)
        with self.assertRaises(ValueError):
            int4_gemm.int4w_bf16a_gemm(torch.zeros(1, K + 64, dtype=torch.bfloat16, device="cuda"),
                                       packed, scales, biases)


@unittest.skipUnless(_CUDA, "CUDA GPU required")
class Int4BudgetTests(unittest.TestCase):
    def test_measured_bytes_per_parameter(self):
        """The VRAM ledger in quant_int4 must match what the kernel shape implies."""
        rows, cols = 512, 4096
        weight = torch.zeros(rows, cols, dtype=torch.bfloat16)
        packed, scales, biases = q4.quantize_int4(weight)
        per_element = (packed.numel() * 4 + scales.numel() * 2 + biases.numel() * 2) / (rows * cols)
        self.assertAlmostEqual(per_element, q4._quantized_bytes(rows * cols) / (rows * cols), places=6)
        self.assertAlmostEqual(per_element, 0.5625, places=6)  # 4 bits + 2xBF16 per 64 weights


if __name__ == "__main__":
    unittest.main()
