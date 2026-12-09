"""quant_int4.py: MLX-compatible affine int4 packing, checkpoint conversion and the VRAM ledger."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash import quant_int4 as q4


def _write_checkpoint(directory: Path, tensors: dict) -> None:
    """Minimal safetensors writer for tests (no torch dependency on the format)."""
    from safetensors.torch import save_file
    save_file({name: tensor.contiguous() for name, tensor in tensors.items()},
              str(directory / "model-00001-of-00001.safetensors"))


class PackingTests(unittest.TestCase):
    def test_nibbles_are_packed_lsb_first(self):
        # Elements 0..7 of the MLX packing: q[i] occupies bits [4i, 4i+4).
        codes = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.int64)
        packed = q4.pack_nibbles(codes)
        self.assertEqual(packed.dtype, torch.uint32)
        self.assertEqual(packed.shape, (1, 1))
        self.assertEqual(int(packed.view(torch.int32)[0, 0]) & 0xFFFFFFFF, 0x87654321)
        self.assertTrue(torch.equal(q4.unpack_nibbles(packed), codes.to(torch.uint8)))

    def test_pack_rejects_out_of_range_codes_and_bad_width(self):
        with self.assertRaises(ValueError):
            q4.pack_nibbles(torch.tensor([[16] + [0] * 7]))
        with self.assertRaises(ValueError):
            q4.pack_nibbles(torch.zeros(1, 7, dtype=torch.int64))

    def test_unpack_rejects_non_uint32(self):
        with self.assertRaises(ValueError):
            q4.unpack_nibbles(torch.zeros(1, 1, dtype=torch.int32))


class QuantizationTests(unittest.TestCase):
    def test_round_trip_stays_close(self):
        torch.manual_seed(0)
        weight = torch.randn(64, 256, dtype=torch.bfloat16) * 0.05
        packed, scales, biases = q4.quantize_int4(weight)
        self.assertEqual(packed.shape, (64, 32))
        self.assertEqual(scales.shape, (64, 4))
        self.assertEqual(scales.dtype, torch.bfloat16)
        restored = q4.dequantize_int4(packed, scales, biases)
        self.assertEqual(restored.shape, weight.shape)
        self.assertLess(q4.relative_l2(weight, restored), 0.12)

    def test_constant_group_is_exact(self):
        weight = torch.full((2, 128), 0.25, dtype=torch.bfloat16)
        packed, scales, biases = q4.quantize_int4(weight)
        self.assertTrue(torch.equal(scales, torch.zeros_like(scales)))
        self.assertTrue(torch.equal(q4.dequantize_int4(packed, scales, biases), weight))

    def test_quantization_is_idempotent_after_dequantize(self):
        torch.manual_seed(1)
        weight = torch.randn(8, 128, dtype=torch.bfloat16)
        packed, scales, biases = q4.quantize_int4(weight)
        again = q4.quantize_int4(q4.dequantize_int4(packed, scales, biases, dtype=torch.float32))
        self.assertTrue(torch.equal(packed, again[0]))

    def test_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            q4.quantize_int4(torch.zeros(4, dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            q4.quantize_int4(torch.zeros(4, 96, dtype=torch.bfloat16))
        packed, scales, biases = q4.quantize_int4(torch.zeros(4, 128, dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            q4.dequantize_int4(packed[:, :1], scales, biases)

    def test_quantizable_selection(self):
        self.assertTrue(q4.quantizable("model.language_model.layers.0.mlp.up_proj.weight", (8192, 4096)))
        self.assertFalse(q4.quantizable("model.language_model.layers.0.mlp.up_proj.bias", (8192,)))
        self.assertFalse(q4.quantizable("model.language_model.layers.0.linear_attn.conv1d.weight", (8192, 1, 4)))
        self.assertFalse(q4.quantizable("x.weight", (8, 100)))  # 100 % 64 != 0
        self.assertFalse(q4.quantizable("model.visual.pos_embed.weight", (2304, 1152)))


class ConvertTests(unittest.TestCase):
    def _tiny_checkpoint(self, directory: Path) -> dict:
        torch.manual_seed(2)
        tensors = {
            "model.language_model.embed_tokens.weight": torch.randn(96, 128, dtype=torch.bfloat16),
            "model.language_model.layers.0.mlp.up_proj.weight": torch.randn(64, 128, dtype=torch.bfloat16),
            "model.language_model.layers.0.input_layernorm.weight": torch.randn(128, dtype=torch.bfloat16),
            "model.language_model.layers.0.linear_attn.conv1d.weight": torch.randn(64, 1, 4, dtype=torch.bfloat16),
            "lm_head.weight": torch.randn(96, 128, dtype=torch.bfloat16),
            "mtp.fc.weight": torch.randn(32, 128, dtype=torch.bfloat16),
        }
        _write_checkpoint(directory, tensors)
        config = {"text_config": {"hidden_size": 128, "num_hidden_layers": 1,
                                  "num_attention_heads": 2, "num_key_value_heads": 1,
                                  "head_dim": 64, "layer_types": ["full_attention"],
                                  "linear_num_value_heads": 2, "linear_key_head_dim": 64,
                                  "linear_value_head_dim": 64}}
        (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return tensors

    def test_conversion_quantizes_dense_weights_and_keeps_the_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, destination = Path(tmp) / "src", Path(tmp) / "dst"
            source.mkdir()
            original = self._tiny_checkpoint(source)
            report = q4.convert_checkpoint(source, destination, log=lambda *_: None)
            self.assertEqual(report["matrices_int4"], 4)  # embed, up_proj, lm_head and mtp.fc
            self.assertEqual(report["dropped_mtp_tensors"], 0)

            from safetensors.torch import load_file
            converted = load_file(str(destination / "model-00001-of-00001.safetensors"))
            name = "model.language_model.layers.0.mlp.up_proj.weight"
            self.assertEqual(converted[name].dtype, torch.uint32)
            self.assertEqual(tuple(converted[name].shape), (64, 16))
            restored = q4.dequantize_int4(converted[name], converted[name.replace(".weight", ".scales")],
                                          converted[name.replace(".weight", ".biases")])
            self.assertLess(q4.relative_l2(original[name], restored), 0.12)
            # Non-dense tensors keep their exact bytes.
            for kept in ("model.language_model.layers.0.input_layernorm.weight",
                         "model.language_model.layers.0.linear_attn.conv1d.weight"):
                self.assertTrue(torch.equal(converted[kept], original[kept]), kept)
            config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["quantization"], {"group_size": 64, "bits": 4, "mode": "affine"})
            self.assertEqual(config[q4.QUANTIZATION_KEY]["packing"], "lsb_first")
            index = json.loads((destination / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertEqual(index["metadata"]["total_size"], report["weight_bytes"])

    def test_drop_mtp_omits_the_draft_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, destination = Path(tmp) / "src", Path(tmp) / "dst"
            source.mkdir()
            self._tiny_checkpoint(source)
            report = q4.convert_checkpoint(source, destination, drop_mtp=True, log=lambda *_: None)
            self.assertEqual(report["dropped_mtp_tensors"], 1)
            from safetensors.torch import load_file
            converted = load_file(str(destination / "model-00001-of-00001.safetensors"))
            self.assertNotIn("mtp.fc.weight", converted)

    def test_refuses_a_populated_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, destination = Path(tmp) / "src", Path(tmp) / "dst"
            source.mkdir()
            destination.mkdir()
            (destination / "keep.txt").write_text("x", encoding="utf-8")
            self._tiny_checkpoint(source)
            with self.assertRaises(ValueError):
                q4.convert_checkpoint(source, destination, log=lambda *_: None)


class LoaderTests(unittest.TestCase):
    def test_load_int4_triple_and_row_concat(self):
        torch.manual_seed(4)
        gate = torch.randn(64, 128, dtype=torch.bfloat16)
        up = torch.randn(64, 128, dtype=torch.bfloat16)
        gate4 = q4.quantize_int4(gate)
        up4 = q4.quantize_int4(up)
        store = {"model.lx.mlp.gate_proj.weight": gate4[0],
                 "model.lx.mlp.gate_proj.scales": gate4[1],
                 "model.lx.mlp.gate_proj.biases": gate4[2],
                 "model.lx.mlp.up_proj.weight": up4[0],
                 "model.lx.mlp.up_proj.scales": up4[1],
                 "model.lx.mlp.up_proj.biases": up4[2]}
        triple = q4.load_int4_triple(store.__getitem__, "model.lx.mlp.gate_proj.weight")
        self.assertEqual(tuple(triple[0].shape), (64, 16))
        self.assertTrue(torch.equal(q4.dequantize_int4(*triple),
                                    q4.dequantize_int4(*gate4)))
        fused = q4.cat_int4_rows([triple, q4.load_int4_triple(store.__getitem__, "model.lx.mlp.up_proj.weight")])
        self.assertEqual(tuple(fused[0].shape), (128, 16))
        self.assertTrue(torch.equal(q4.dequantize_int4(*fused),
                                    q4.dequantize_int4(*q4.cat_int4_rows([gate4, up4]))))

    def test_load_int4_triple_rejects_an_unconverted_checkpoint(self):
        store = {"w.weight": torch.zeros(64, 128, dtype=torch.bfloat16),
                 "w.scales": torch.zeros(64, 2, dtype=torch.bfloat16),
                 "w.biases": torch.zeros(64, 2, dtype=torch.bfloat16)}
        with self.assertRaises(ValueError):
            q4.load_int4_triple(store.__getitem__, "w.weight")

    def test_load_int4_triple_rejects_mismatched_scales(self):
        packed, scales, biases = q4.quantize_int4(torch.zeros(64, 128, dtype=torch.bfloat16))
        store = {"w.weight": packed, "w.scales": scales[:, :1], "w.biases": biases[:, :1]}
        with self.assertRaises(ValueError):
            q4.load_int4_triple(store.__getitem__, "w.weight")


class PlanTests(unittest.TestCase):
    def test_ledger_compares_bf16_fp8_and_int4(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source / "config.json").write_text(json.dumps({
                "text_config": {"hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 2,
                                "num_key_value_heads": 1, "head_dim": 64,
                                "layer_types": ["full_attention", "linear_attention"],
                                "linear_num_value_heads": 2, "linear_key_head_dim": 64,
                                "linear_value_head_dim": 64}}), encoding="utf-8")
            _write_checkpoint(source, {
                "model.language_model.embed_tokens.weight": torch.zeros(96, 128, dtype=torch.bfloat16),
                "lm_head.weight": torch.zeros(96, 128, dtype=torch.bfloat16),
                "model.language_model.layers.0.self_attn.q_proj.weight":
                    torch.zeros(64, 128, dtype=torch.bfloat16),
                "model.language_model.layers.0.input_layernorm.weight":
                    torch.zeros(128, dtype=torch.bfloat16),
            })
            plan = q4.plan_checkpoint(source, max_len=1024, vram_mib=None)
            bf16 = sum(values["bf16"] for values in plan["buckets"].values())
            fp8 = sum(values["fp8"] for values in plan["buckets"].values())
            int4 = sum(values["int4"] for values in plan["buckets"].values())
            self.assertLess(int4, fp8)
            self.assertLess(fp8, bf16)
            self.assertEqual(plan["kv_bytes_per_token"], 1 * 2 * 1 * 64)  # one attention layer
            self.assertIn("int4 weights", q4.format_plan(plan, overhead_mib=0))

            hosted = q4.plan_checkpoint(source, max_len=1024, embed_host=True, lm_head_host=True)
            self.assertEqual(hosted["buckets"]["embed"]["int4"], 0.0)
            self.assertEqual(hosted["buckets"]["lm_head"]["fp8"], 0.0)

    def test_selftest_cli_runs(self):
        self.assertEqual(q4.main(["selftest", "--rows", "32", "--cols", "128"]), 0)


if __name__ == "__main__":
    unittest.main()
