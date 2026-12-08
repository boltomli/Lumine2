"""Host-resident embed_tokens / lm_head shortlist: zero-copy reads and exact parity."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash import quant_int4 as q4
from sash.kernels import int4_gemm, pinned_host

_CUDA = torch.cuda.is_available() and getattr(torch.version, "hip", None) is None
if _CUDA:
    from sash.kernels.pinned_embed import get_cuda_host_dev_ptr


def _zero_copy_available() -> bool:
    if not _CUDA:
        return False
    probe = torch.zeros((2, 2), dtype=torch.bfloat16).pin_memory()
    return get_cuda_host_dev_ptr(probe) is not None


class PinnedHostMatrixTests(unittest.TestCase):
    def test_rejects_non_2d(self):
        with self.assertRaises(ValueError):
            pinned_host.PinnedHostMatrix(torch.zeros(4, dtype=torch.bfloat16))

    @unittest.skipUnless(_CUDA, "CUDA GPU required")
    def test_int4_shapes_and_bytes(self):
        weight = torch.randn(128, 256, dtype=torch.bfloat16)
        packed, scales, biases = q4.quantize_int4(weight)
        try:
            embedding = pinned_host.PinnedEmbedding(packed=packed, scales=scales, biases=biases)
        except RuntimeError as exc:  # zero-copy unavailable on this build
            self.skipTest(str(exc))
        self.assertEqual((embedding.vocab, embedding.hidden), (128, 256))
        self.assertEqual(embedding.nbytes, packed.numel() * 4 + scales.numel() * 4)

    @unittest.skipUnless(_CUDA, "CUDA GPU required")
    def test_int4_embedding_matches_a_dequantized_reference(self):
        if not _zero_copy_available():
            self.skipTest("cudaHostGetDevicePointer unavailable")
        torch.manual_seed(0)
        vocab, hidden = 512, 1024
        weight = torch.randn(vocab, hidden, dtype=torch.bfloat16) * 0.02
        packed, scales, biases = q4.quantize_int4(weight)
        embedding = pinned_host.PinnedEmbedding(packed=packed, scales=scales, biases=biases)
        dense = q4.dequantize_int4(packed, scales, biases).cuda()

        for shape in ((1, 1), (1, 4), (2, 7)):
            ids = torch.randint(0, vocab, shape, device="cuda", dtype=torch.long)
            actual = embedding.lookup(ids)
            self.assertEqual(actual.shape, (*shape, hidden))
            self.assertTrue(torch.equal(actual, F.embedding(ids, dense)), shape)

    @unittest.skipUnless(_CUDA, "CUDA GPU required")
    def test_int4_embedding_is_cuda_graph_compatible(self):
        if not _zero_copy_available():
            self.skipTest("cudaHostGetDevicePointer unavailable")
        torch.manual_seed(1)
        vocab, hidden = 128, 512
        weight = torch.randn(vocab, hidden, dtype=torch.bfloat16)
        packed, scales, biases = q4.quantize_int4(weight)
        embedding = pinned_host.PinnedEmbedding(packed=packed, scales=scales, biases=biases)
        ids = torch.tensor([[3, 17, 127, 0]], device="cuda", dtype=torch.long)
        expected = embedding.lookup(ids)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = embedding.lookup(ids)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(captured, expected))

    @unittest.skipUnless(_CUDA, "CUDA GPU required")
    def test_bf16_path_is_the_existing_pinned_embed(self):
        if not _zero_copy_available():
            self.skipTest("cudaHostGetDevicePointer unavailable")
        torch.manual_seed(2)
        weight = torch.randn(64, 256, dtype=torch.bfloat16)
        embedding = pinned_host.PinnedEmbedding(weight=weight)
        self.assertEqual(embedding.kind, "bf16")
        ids = torch.tensor([[5, 63]], device="cuda", dtype=torch.long)
        self.assertTrue(torch.equal(embedding.lookup(ids), F.embedding(ids, weight.cuda())))


class PinnedHeadTests(unittest.TestCase):
    @unittest.skipUnless(_CUDA, "CUDA GPU required")
    def test_shortlist_matches_the_resident_head(self):
        if not _zero_copy_available():
            self.skipTest("cudaHostGetDevicePointer unavailable")
        torch.manual_seed(3)
        vocab, hidden = 4096, 512
        weight = torch.randn(vocab, hidden, dtype=torch.bfloat16) * 0.02
        packed, scales, biases = q4.quantize_int4(weight)
        head = pinned_host.PinnedHead(packed, scales, biases)
        self.assertEqual((head.rows, head.cols), (vocab, hidden))
        ids = torch.tensor([4095, 0, 17, 17, 2048], device="cuda", dtype=torch.long)

        short_packed, short_scales, short_biases = head.shortlist(ids)
        x = (torch.randn(2, hidden, dtype=torch.float32) * 0.1).to(torch.bfloat16).cuda()
        shortlisted = int4_gemm.int4w_bf16a_gemm(x, short_packed, short_scales, short_biases)
        resident = int4_gemm.int4w_bf16a_gemm(x, packed.cuda(), scales.cuda(), biases.cuda())
        self.assertTrue(torch.equal(shortlisted, resident.index_select(1, ids)))

    def test_shortlist_rejects_bf16_input(self):
        with self.assertRaises(ValueError):
            pinned_host.PinnedHead(torch.zeros(4, 2, dtype=torch.bfloat16),
                                   torch.zeros(4, 4, dtype=torch.bfloat16),
                                   torch.zeros(4, 4, dtype=torch.bfloat16))


if __name__ == "__main__":
    unittest.main()
