"""MTP_ENABLED=0: the non-speculative single-token decode path.

Covers the config wiring, the T=1 decode step, and -- on a CUDA box -- that
the one-token GDN kernels reproduce the T=4 ones step by step and that the
one-token sampler and grammar scan agree with the speculative ones.
"""
import ast
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sash import config

REPO = Path(__file__).resolve().parents[1]
ENGINE_PATH = REPO / "sash" / "engine.py"

CUDA = torch.cuda.is_available()
MODEL = os.environ.get("MODEL_PATH", r"C:\Users\lisong\models\Lumine2-int4")
HAS_MODEL = Path(MODEL).is_dir()


class ConfigTests(unittest.TestCase):
    def test_mtp_enabled_zero_is_accepted(self):
        env = {"MTP_ENABLED": "0"}
        config.apply_defaults(env)
        self.assertEqual(env["MTP_ENABLED"], "0")
        # Without a draft head there is nothing for the proposal-side
        # features to attach to, so they are switched off with it.
        self.assertEqual(env["PHASE_ADAPTIVE_DRAFT"], "0")
        self.assertEqual(env["MTP_ACTION_GRAMMAR"], "0")
        self.assertEqual(env["MTP_LOCAL_PREFILL"], "0")

    def test_mtp_enabled_zero_rejects_the_draft_side_features(self):
        for name in ("PHASE_ADAPTIVE_DRAFT", "MTP_ACTION_GRAMMAR", "MTP_LOCAL_PREFILL"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                config.apply_defaults({"MTP_ENABLED": "0", name: "1"})

    def test_mtp_enabled_one_keeps_the_draft_side_features_available(self):
        env = {"MTP_ENABLED": "1"}
        config.apply_defaults(env)
        self.assertEqual(env["MTP_ENABLED"], "1")

    def test_prefill_chunk_is_a_declared_setting(self):
        env = {}
        config.apply_defaults(env)
        self.assertEqual(env["PREFILL_CHUNK"], "2048")
        self.assertEqual(config.get_int("PREFILL_CHUNK", environ={"PREFILL_CHUNK": "512"}), 512)
        self.assertIn("PREFILL_CHUNK", config.snapshot())


class DecodeStepTests(unittest.TestCase):
    """The T=1 step is lifted out of engine.py, which needs CUDA to import."""

    def _executor_class(self, names):
        tree = ast.parse(ENGINE_PATH.read_text(encoding="utf-8"))
        cls = next(n for n in tree.body
                   if isinstance(n, ast.ClassDef) and n.name == "GraphExecutor")
        cls.body = [n for n in cls.body if getattr(n, "name", None) in names]
        ns = {"torch": torch}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "engine.py", "exec"), ns)
        return ns["GraphExecutor"]

    def test_decode_stats_counts_steps_when_there_are_no_drafts(self):
        ex = self._executor_class({"_decode_stats"})()
        ex.mtp_enabled = False
        self.assertEqual(ex._decode_stats(5, 0, 0), (0.0, 5))
        ex.mtp_enabled = True
        self.assertEqual(ex._decode_stats(5, 15, 7), (7 / 15, 15))

    def test_decode_step_t1_emits_one_token_and_advances_the_cursors(self):
        ex = self._executor_class({"decode_step_t1"})()
        ex.cos1 = torch.zeros(1, 2)
        ex.sin1 = torch.zeros(1, 2)
        ex.tok1 = torch.zeros(1, 1, dtype=torch.long)
        ex.t1_sampled = torch.tensor([1234], dtype=torch.int32)
        ex.t1_graph = SimpleNamespace(replay=lambda: None)
        ex._rope_at = lambda pos, n: (torch.zeros(n, 2), torch.zeros(n, 2))
        seen = []
        ex._advance_phase_cpu = seen.append
        req = SimpleNamespace(pos=10, rope_pos=20)

        emitted, n_acc, draft = ex.decode_step_t1(req, torch.tensor([[7]], dtype=torch.long))

        self.assertEqual(n_acc, 0)
        self.assertIsNone(draft)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(ex._emitted_token_ids, [1234])
        self.assertEqual(seen, [1234])
        self.assertEqual(req.pos, 11)
        self.assertEqual(req.rope_pos, 21)
        self.assertEqual(ex._step_kv_rows, 1)
        self.assertEqual(ex._last_step_drafts, 0)
        self.assertEqual(ex._last_step_accept_count, 0)


@unittest.skipUnless(CUDA, "CUDA GPU required")
class KernelTests(unittest.TestCase):
    def test_gdn_t1_conv_reproduces_the_t4_conv_step_by_step(self):
        from sash.kernels.gdn_t1 import causal_conv1d_t1
        from sash.kernels.gdn_t4 import causal_conv1d_t4

        torch.manual_seed(0)
        dim = 64
        weight = (torch.randn(dim, 4, device="cuda", dtype=torch.bfloat16) * 0.1)
        # The engine keeps the conv state as a permuted view: [DIM, 3] with
        # the three history slots strided by DIM, not contiguous.
        def new_state():
            return torch.zeros(1, 3, dim, device="cuda", dtype=torch.bfloat16).permute(0, 2, 1)
        state4 = new_state()
        state1 = new_state()
        mids = [new_state() for _ in range(3)]
        x = torch.randn(1, 4, dim, device="cuda", dtype=torch.bfloat16)

        out4 = causal_conv1d_t4(x, state4, mids[0], mids[1], mids[2], weight)
        for i in range(4):
            out1 = causal_conv1d_t1(x[:, i:i + 1], state1, weight)
            torch.testing.assert_close(out1[:, 0], out4[:, i], rtol=0, atol=0)
        torch.testing.assert_close(state1, state4, rtol=0, atol=0)

    def test_gdn_t1_recurrence_reproduces_the_t4_recurrence_step_by_step(self):
        from sash.kernels.gdn_t1 import gdn_t1
        from sash.kernels.gdn_t4 import gdn_t4

        torch.manual_seed(1)
        heads, vheads, dim = 4, 8, 32
        a_log = torch.randn(vheads, device="cuda", dtype=torch.float32)
        dt = torch.randn(vheads, device="cuda", dtype=torch.float32)
        a = torch.randn(1, 4, vheads, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(1, 4, vheads, device="cuda", dtype=torch.bfloat16)
        # The engine builds q, k and v as slices of one packed projection, so
        # they share a token stride.  The T=4 kernel walks v with q's stride.
        qk_inner = heads * dim
        packed = torch.randn(1, 4, 2 * qk_inner + vheads * dim,
                             device="cuda", dtype=torch.bfloat16)
        q = packed[..., :qk_inner].view(1, 4, heads, dim)
        k = packed[..., qk_inner:2 * qk_inner].view(1, 4, heads, dim)
        v = packed[..., 2 * qk_inner:].view(1, 4, vheads, dim)
        h4 = torch.zeros(1, vheads, dim, dim, device="cuda", dtype=torch.float32)
        h1 = h4.clone()

        out4, _, _, _ = gdn_t4(a_log, a, b, dt, q, k, v, h4, scale=dim ** -0.5)
        for i in range(4):
            out1 = gdn_t1(a_log, a[:, i:i + 1], b[:, i:i + 1], dt,
                          q[:, i:i + 1], k[:, i:i + 1], v[:, i:i + 1], h1,
                          scale=dim ** -0.5)
            torch.testing.assert_close(out1[:, 0], out4[:, i], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(h1, h4, rtol=1e-5, atol=1e-5)

    def test_sample_t1_draws_the_only_token_with_mass(self):
        from sash.kernels.spec_sampler_exact_parallel import sample_t1

        p = torch.full((1, 64), -1e30, device="cuda", dtype=torch.float32)
        p[0, 7] = 0.0
        seed = torch.zeros((), dtype=torch.int64, device="cuda")
        counter = torch.zeros((), dtype=torch.int64, device="cuda")
        got = sample_t1(p, seed, counter)
        self.assertEqual(int(got.item()), 7)
        self.assertEqual(int(counter.item()), 1)

    def test_sample_t1_advances_the_request_counter(self):
        from sash.kernels.spec_sampler_exact_parallel import sample_t1

        p = torch.zeros(1, 32, device="cuda", dtype=torch.float32)
        seed = torch.zeros((), dtype=torch.int64, device="cuda")
        counter = torch.zeros((), dtype=torch.int64, device="cuda")
        for expected in (1, 2, 3):
            sample_t1(p, seed, counter)
            self.assertEqual(int(counter.item()), expected)


@unittest.skipUnless(CUDA and HAS_MODEL, "CUDA GPU and the local checkpoint are required")
class GrammarTests(unittest.TestCase):
    def _grammar(self):
        os.environ["GRAMMAR_SPARSE_HEAD"] = "0"
        from transformers import AutoTokenizer

        from sash.kernels.action_grammar_gpu import DeviceActionGrammar
        from sash.protocol.action_grammar import build_from_tokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        compiled = build_from_tokenizer(tokenizer, vocab_size=248320)
        return compiled, DeviceActionGrammar(compiled, device="cuda", weights=None)

    def test_scan_one_matches_the_first_state_of_the_four_token_scan(self):
        compiled, grammar = self._grammar()
        markers = compiled.metadata["marker_ids"]
        first = markers["<|action_start|>"]
        token = torch.tensor([first], dtype=torch.long, device="cuda")
        one = grammar.scan_one(token)
        four = grammar.scan(torch.tensor([[first, first, first, first]],
                                         dtype=torch.long, device="cuda"))
        self.assertEqual(int(one[0].item()), int(four[0].item()))

    def test_commit_one_commits_the_state_after_the_single_token(self):
        compiled, grammar = self._grammar()
        markers = compiled.metadata["marker_ids"]
        token = torch.tensor([markers["<|action_start|>"]], dtype=torch.long, device="cuda")
        states = grammar.scan_one(token)
        grammar.commit_one(states)
        self.assertEqual(int(grammar.state.item()), int(states[0].item()))
        self.assertFalse(bool(grammar.invalid_commit.item()))

    def test_commit_one_keeps_the_state_when_the_token_is_illegal(self):
        _, grammar = self._grammar()
        states = torch.tensor([-1], dtype=torch.int32, device="cuda")
        before = int(grammar.state.item())
        grammar.commit_one(states)
        self.assertEqual(int(grammar.state.item()), before)
        self.assertTrue(bool(grammar.invalid_commit.item()))


@unittest.skipUnless(CUDA, "CUDA GPU required")
class Fp8LoaderTests(unittest.TestCase):
    """The FP8 loader must skip the draft head the same way the int4 one does.

    The int4 artifact is what the low-VRAM profile uses, but the FP8 loader
    reads the same keys and must not build a draft head the engine cannot use.
    """

    @classmethod
    def setUpClass(cls):
        import tempfile

        from safetensors.torch import save_file

        from tests.test_int4_engine import _tiny_config, _tiny_shapes

        cls._tmp = tempfile.TemporaryDirectory()
        base = Path(cls._tmp.name)
        torch.manual_seed(0)
        for name, keep_mtp in (("with_head", True), ("without_head", False)):
            path = base / name
            path.mkdir()
            shapes = _tiny_shapes()
            if not keep_mtp:
                shapes = {k: v for k, v in shapes.items() if not k.startswith("mtp.")}
            tensors = {n: torch.randn(*shape, dtype=torch.bfloat16) * 0.05
                       for n, shape in shapes.items()}
            save_file(tensors, str(path / "model-00001-of-00001.safetensors"))
            (path / "config.json").write_text(json.dumps(_tiny_config()), encoding="utf-8")
            setattr(cls, name, path)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _load(self, model, mtp_enabled):
        import subprocess

        env = dict(os.environ)
        for name in ("GRAMMAR_SPARSE_HEAD", "PHASE_ADAPTIVE_DRAFT", "MTP_ACTION_GRAMMAR",
                     "MTP_ENABLED", "WEIGHT_QUANT", "ACTION_GRAMMAR", "MTP_LOCAL_PREFILL"):
            env.pop(name, None)
        env.update({"MODEL_PATH": str(model), "WEIGHT_QUANT": "fp8",
                    "MTP_ENABLED": mtp_enabled, "ACTION_GRAMMAR": "0",
                    "SKIP_ENGINE_WARMUP": "1", "PYTHONUTF8": "1"})
        code = ("import json, os\n"
                "from sash import engine\n"
                "w = engine.load_weights(os.environ['MODEL_PATH'])\n"
                "print('RESULT ' + json.dumps({'mtp': w.mtp is not None}))\n")
        return subprocess.run([sys.executable, "-c", code], env=env,
                              capture_output=True, text=True,
                              encoding="utf-8", errors="replace")

    def test_fp8_loader_keeps_the_draft_head_when_mtp_is_on(self):
        proc = self._load(self.with_head, "1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"mtp": true', proc.stdout)

    def test_fp8_loader_skips_the_draft_head_when_mtp_is_off(self):
        proc = self._load(self.without_head, "0")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"mtp": false', proc.stdout)

    def test_fp8_loader_refuses_a_headless_artifact_when_mtp_is_on(self):
        proc = self._load(self.without_head, "1")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("MTP_ENABLED=0", proc.stderr)


if __name__ == "__main__":
    unittest.main()
