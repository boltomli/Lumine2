"""WEIGHT_QUANT=int4: the loader assembles `_W4` handles the eager path can run.

Builds a two-layer checkpoint with the real tensor names, converts it to the int4
artifact with `sash.quant_int4`, then imports `sash.engine` in a subprocess (the
module resolves MODEL_PATH, geometry and hardware at import time, so it cannot be
re-imported per test in one process) and checks:

* every dense matrix of the trunk, the MTP head and the output head arrives as a
  `_W4` handle with the fused row layout the decode path expects;
* `embed_tokens` is host-resident int4 and its lookup matches a dequantized
  reference bit-for-bit;
* a real int4 GEMM through `engine.fp8w_bf16a_gemm` matches a dequantize-then-
  matmul reference, i.e. the dispatch shim reaches the int4 kernel.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash import quant_int4 as q4

CUDA = torch.cuda.is_available()

HIDDEN, INTER, VOCAB = 64, 128, 256
DN_KEY_HEADS, DN_VAL_HEADS, DN_DIM = 1, 2, 32
QFUSED = (DN_KEY_HEADS + DN_KEY_HEADS + DN_VAL_HEADS) * DN_DIM      # in_proj_qkv rows
ATTN_Q = 2 * HIDDEN                                                  # attn_output_gate


def _tiny_config() -> dict:
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "dtype": "bfloat16",
        "text_config": {
            "hidden_size": HIDDEN,
            "intermediate_size": INTER,
            "num_hidden_layers": 2,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": HIDDEN,
            "vocab_size": VOCAB,
            "max_position_embeddings": 1024,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": DN_KEY_HEADS,
            "linear_num_value_heads": DN_VAL_HEADS,
            "linear_key_head_dim": DN_DIM,
            "linear_value_head_dim": DN_DIM,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
        },
    }


def _mlp(prefix: str) -> dict:
    return {prefix + "mlp.gate_proj.weight": (INTER, HIDDEN),
            prefix + "mlp.up_proj.weight": (INTER, HIDDEN),
            prefix + "mlp.down_proj.weight": (HIDDEN, INTER)}


def _tiny_shapes() -> dict:
    shapes = {
        "model.language_model.embed_tokens.weight": (VOCAB, HIDDEN),
        "model.language_model.norm.weight": (HIDDEN,),
        "lm_head.weight": (VOCAB, HIDDEN),
        # layer 0: gated delta net
        "model.language_model.layers.0.input_layernorm.weight": (HIDDEN,),
        "model.language_model.layers.0.post_attention_layernorm.weight": (HIDDEN,),
        "model.language_model.layers.0.linear_attn.conv1d.weight": (QFUSED, 1, 4),
        "model.language_model.layers.0.linear_attn.A_log": (DN_VAL_HEADS,),
        "model.language_model.layers.0.linear_attn.dt_bias": (DN_VAL_HEADS,),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": (QFUSED, HIDDEN),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": (DN_VAL_HEADS * DN_DIM, HIDDEN),
        "model.language_model.layers.0.linear_attn.in_proj_b.weight": (DN_VAL_HEADS, HIDDEN),
        "model.language_model.layers.0.linear_attn.in_proj_a.weight": (DN_VAL_HEADS, HIDDEN),
        "model.language_model.layers.0.linear_attn.out_proj.weight": (HIDDEN, HIDDEN),
        "model.language_model.layers.0.linear_attn.norm.weight": (DN_DIM,),
        # layer 1: full attention (attn_output_gate doubles q_proj)
        "model.language_model.layers.1.input_layernorm.weight": (HIDDEN,),
        "model.language_model.layers.1.post_attention_layernorm.weight": (HIDDEN,),
        "model.language_model.layers.1.self_attn.q_proj.weight": (ATTN_Q, HIDDEN),
        "model.language_model.layers.1.self_attn.k_proj.weight": (HIDDEN, HIDDEN),
        "model.language_model.layers.1.self_attn.v_proj.weight": (HIDDEN, HIDDEN),
        "model.language_model.layers.1.self_attn.o_proj.weight": (HIDDEN, HIDDEN),
        "model.language_model.layers.1.self_attn.q_norm.weight": (HIDDEN,),
        "model.language_model.layers.1.self_attn.k_norm.weight": (HIDDEN,),
        # MTP draft head
        "mtp.pre_fc_norm_hidden.weight": (HIDDEN,),
        "mtp.pre_fc_norm_embedding.weight": (HIDDEN,),
        "mtp.fc.weight": (HIDDEN, 2 * HIDDEN),
        "mtp.layers.0.input_layernorm.weight": (HIDDEN,),
        "mtp.layers.0.post_attention_layernorm.weight": (HIDDEN,),
        "mtp.layers.0.self_attn.q_proj.weight": (ATTN_Q, HIDDEN),
        "mtp.layers.0.self_attn.k_proj.weight": (HIDDEN, HIDDEN),
        "mtp.layers.0.self_attn.v_proj.weight": (HIDDEN, HIDDEN),
        "mtp.layers.0.self_attn.o_proj.weight": (HIDDEN, HIDDEN),
        "mtp.layers.0.self_attn.q_norm.weight": (HIDDEN,),
        "mtp.layers.0.self_attn.k_norm.weight": (HIDDEN,),
        "mtp.norm.weight": (HIDDEN,),
    }
    shapes.update(_mlp("model.language_model.layers.0."))
    shapes.update(_mlp("model.language_model.layers.1."))
    shapes.update(_mlp("mtp.layers.0."))
    return shapes


_SUBPROCESS = textwrap.dedent('''
    import json, os, sys
    import torch
    from sash import engine, quant_int4 as q4

    model = os.environ["INT4_MODEL"]
    w = engine.load_weights(model)
    out = {"types": {}, "shapes": {}}

    layer_gdn, layer_attn = w.layers
    handles = {
        "gdn.in": layer_gdn.in_fp8,
        "gdn.out": layer_gdn.out_fp8,
        "gdn.gateup": layer_gdn.gateup_fp8,
        "gdn.down": layer_gdn.down_fp8,
        "attn.qkv": layer_attn.qkv_fp8,
        "attn.o": layer_attn.o_fp8,
        "lm_head": w.lm_fp8,
        "mtp.fc": w.mtp.fc_fp8,
        "mtp.down": w.mtp.down_fp8,
    }
    for name, handle in handles.items():
        out["types"][name] = type(handle).__name__
        out["shapes"][name] = list(handle.shape)
    out["in_split"] = list(layer_gdn.in_split)
    out["draft_ids_present"] = w.draft_ids is not None
    out["embed_class"] = type(w.embed).__name__
    out["embed_kind"] = getattr(w.embed, "kind", None)

    ids = torch.tensor([[0, 3, 255], [17, 17, 128]], device="cuda", dtype=torch.long)
    got = engine._embed(w, ids)
    flat = ids.reshape(-1).cpu()
    if hasattr(w.embed, "weight_host"):                  # pinned BF16 table
        ref = torch.nn.functional.embedding(ids, w.embed.weight_host.cuda())
    else:
        if hasattr(w.embed, "weight"):                   # pinned int4 table
            packed, scales, biases = (w.embed.weight.host, w.embed.scales.host, w.embed.biases.host)
        else:                                            # device-resident `_W4`
            packed, scales, biases = w.embed.packed.cpu(), w.embed.scales.cpu(), w.embed.biases.cpu()
        ref = q4.dequantize_int4(packed.index_select(0, flat), scales.index_select(0, flat),
                                 biases.index_select(0, flat), dtype=torch.bfloat16).cuda().reshape(got.shape)
    out["embed_exact"] = bool(torch.equal(got, ref))

    # The dispatch shim must reach the int4 kernel: compare one real matrix.
    x = (torch.randn(4, layer_attn.gateup_fp8.shape[1], device="cuda") * 0.1).to(torch.bfloat16)
    got = engine.fp8w_bf16a_gemm(x, layer_attn.gateup_fp8, layer_attn.gateup_s)
    dense = q4.dequantize_int4(layer_attn.gateup_fp8.packed, layer_attn.gateup_fp8.scales,
                               layer_attn.gateup_fp8.biases, dtype=torch.bfloat16).cuda()
    torch.testing.assert_close(got.float(), torch.matmul(x.float(), dense.float().t()),
                               atol=0.05, rtol=0.05)
    out["gemm_ok"] = True
    out["settings"] = {k: os.environ.get(k) for k in
                       ("WEIGHT_QUANT", "GRAMMAR_SPARSE_HEAD", "PHASE_ADAPTIVE_DRAFT")}
    print("RESULT " + json.dumps(out))
''')


@unittest.skipUnless(CUDA, "CUDA GPU required")
class Int4EngineLoaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        base = Path(cls._tmp.name)
        cls.src = base / "bf16"
        cls.dst = base / "int4"
        cls.src.mkdir()
        torch.manual_seed(0)
        tensors = {name: torch.randn(*shape, dtype=torch.bfloat16) * 0.05
                   for name, shape in _tiny_shapes().items()}
        from safetensors.torch import save_file
        save_file(tensors, str(cls.src / "model-00001-of-00001.safetensors"))
        (cls.src / "config.json").write_text(json.dumps(_tiny_config()), encoding="utf-8")
        q4.convert_checkpoint(cls.src, cls.dst, log=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _run(self, **extra_env) -> dict:
        env = dict(os.environ)
        # Other test modules import sash.server, whose import-time apply_defaults()
        # writes the default value of every setting into this process' environ.  The
        # int4 path refuses an explicitly enabled grammar sparse head, so drop the
        # three settings it forces off and let the child derive them itself.
        for name in ("GRAMMAR_SPARSE_HEAD", "PHASE_ADAPTIVE_DRAFT", "MTP_ACTION_GRAMMAR"):
            env.pop(name, None)
        env.update({"MODEL_PATH": str(self.dst), "INT4_MODEL": str(self.dst),
                    "WEIGHT_QUANT": "int4", "PINNED_EMBED_OFFLOAD": "1",
                    "EMBED_HOST_DTYPE": "int4", "MAX_LEN": "512", "MTP_KV_LEN": "256",
                    "TP_SIZE": "1", "PYTHONPATH": str(ROOT)})
        env.update(extra_env)
        result = subprocess.run([sys.executable, "-c", _SUBPROCESS], env=env,
                                capture_output=True, text=True,
                                encoding="utf-8", errors="replace", cwd=str(ROOT))
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        line = next(line for line in result.stdout.splitlines() if line.startswith("RESULT "))
        return json.loads(line[len("RESULT "):])

    def test_loader_builds_int4_handles_with_fused_layouts(self):
        out = self._run()
        self.assertEqual(set(out["types"].values()), {"_W4"}, out["types"])
        self.assertEqual(out["shapes"]["attn.qkv"], [ATTN_Q + 2 * HIDDEN, HIDDEN])
        self.assertEqual(out["shapes"]["attn.o"], [HIDDEN, HIDDEN])
        self.assertEqual(out["shapes"]["gdn.gateup"], [2 * INTER, HIDDEN])
        self.assertEqual(out["shapes"]["gdn.down"], [HIDDEN, INTER])
        self.assertEqual(out["shapes"]["gdn.in"], [QFUSED + DN_VAL_HEADS * DN_DIM + 2 + 2, HIDDEN])
        self.assertEqual(out["in_split"], [QFUSED, DN_VAL_HEADS * DN_DIM, DN_VAL_HEADS])
        self.assertEqual(out["shapes"]["lm_head"], [VOCAB, HIDDEN])
        self.assertEqual(out["shapes"]["mtp.fc"], [HIDDEN, 2 * HIDDEN])
        self.assertFalse(out["draft_ids_present"])   # shortlist is built for the real vocab
        self.assertEqual(out["settings"]["WEIGHT_QUANT"], "int4")
        self.assertEqual(out["settings"]["GRAMMAR_SPARSE_HEAD"], "0")   # forced off by config
        self.assertEqual(out["settings"]["PHASE_ADAPTIVE_DRAFT"], "0")

    def test_host_embed_and_gemm_dispatch(self):
        out = self._run()
        self.assertEqual(out["embed_class"], "PinnedEmbedding")
        self.assertEqual(out["embed_kind"], "int4")
        self.assertTrue(out["embed_exact"])
        self.assertTrue(out["gemm_ok"])

    def test_bf16_host_embed_dequantizes_the_table(self):
        out = self._run(EMBED_HOST_DTYPE="bf16")
        self.assertEqual(out["embed_class"], "PinnedBF16Embedding")

    def test_device_resident_embed_when_pinning_is_off(self):
        out = self._run(PINNED_EMBED_OFFLOAD="0")
        self.assertEqual(out["embed_class"], "_W4")
        self.assertTrue(out["embed_exact"])


if __name__ == "__main__":
    unittest.main()
