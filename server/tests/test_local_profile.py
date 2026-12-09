"""local_profile: pick the int4 serving profile from free VRAM, and check an artifact."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash import local_profile as lp


class SelectionTests(unittest.TestCase):
    def test_largest_profile_that_fits_is_chosen(self):
        needs = {name: lp.PROFILES[name].demand_mib + lp.MARGIN_MIB for name in lp.ORDER}
        self.assertEqual(lp.select_profile(needs["720p"])[0].name, "720p")
        self.assertEqual(lp.select_profile(needs["720p"] - 1)[0].name, "360p")
        self.assertEqual(lp.select_profile(needs["360p"])[0].name, "360p")
        self.assertEqual(lp.select_profile(needs["360p"] - 1)[0].name, "minimal")
        self.assertEqual(lp.select_profile(needs["minimal"] + 4000)[0].name, "720p")

    def test_the_ladder_follows_the_measured_demand(self):
        # Demand is the server's own allocation, measured with a real game prompt.
        needs = {name: lp.PROFILES[name].demand_mib + lp.MARGIN_MIB for name in lp.ORDER}
        self.assertEqual(lp.select_profile(needs["720p"])[0].name, "720p")
        self.assertEqual(lp.select_profile(needs["360p"])[0].name, "360p")
        self.assertEqual(lp.select_profile(needs["minimal"])[0].name, "minimal")

    def test_a_card_with_a_desktop_picks_the_small_profile(self):
        # 6 GB class card: the server's own 5731 MiB leaves too little for the
        # desktop, so only the smallest profile is offered, and it says so.
        profile, reason = lp.select_profile(5080)
        self.assertEqual(profile.name, "minimal")
        self.assertEqual(profile.frame_size, "640x360")
        self.assertIn("nothing fits", reason)
        profile, reason = lp.select_profile(6025)
        self.assertEqual(profile.name, "360p")
        self.assertEqual(profile.frame_size, "640x360")

    def test_nothing_fits_reports_the_shortfall(self):
        profile, reason = lp.select_profile(3000)
        self.assertEqual(profile.name, "minimal")
        self.assertIn("nothing fits", reason)

    def test_explicit_choice_wins_and_warns_when_short(self):
        profile, reason = lp.select_profile(9000, requested="minimal")
        self.assertEqual(profile.name, "minimal")
        self.assertIn("requested", reason)
        profile, reason = lp.select_profile(1000, requested="720p")
        self.assertEqual(profile.name, "720p")
        self.assertIn("short", reason)

    def test_unknown_profile_is_rejected(self):
        with self.assertRaises(ValueError):
            lp.select_profile(8000, requested="4090")

    def test_profiles_are_ordered_by_demand(self):
        demand = [lp.PROFILES[name].demand_mib for name in lp.ORDER]
        self.assertEqual(demand, sorted(demand, reverse=True))


class ProfileTests(unittest.TestCase):
    def test_settings_carry_the_int4_contract(self):
        settings = lp.PROFILES["360p"].settings()
        self.assertEqual(settings["WEIGHT_QUANT"], "int4")
        for forced in ("GRAMMAR_SPARSE_HEAD", "PHASE_ADAPTIVE_DRAFT", "MTP_ACTION_GRAMMAR"):
            self.assertEqual(settings[forced], "0", forced)
        self.assertEqual(settings["PINNED_EMBED_OFFLOAD"], "1")
        self.assertEqual(settings["EMBED_HOST_DTYPE"], "int4")
        self.assertEqual(settings["KV_CACHE_DTYPE"], "fp8")
        self.assertEqual((settings["MAX_LEN"], settings["MTP_KV_LEN"]), ("8192", "128"))

    def test_overrides_ignore_none_and_apply_values(self):
        profile = lp.PROFILES["360p"]
        self.assertIs(profile.with_overrides(max_len=None, mtp_kv_len=None), profile)
        bigger = profile.with_overrides(max_len=4096, frame_size="1280x720")
        self.assertEqual((bigger.max_len, bigger.frame_size), (4096, "1280x720"))
        self.assertEqual(bigger.name, "360p")

    def test_prompt_budget(self):
        self.assertIsNone(lp.check_prompt_budget(lp.PROFILES["360p"]))
        self.assertIsNone(lp.check_prompt_budget(lp.PROFILES["720p"]))
        too_small = lp.PROFILES["360p"].with_overrides(max_len=1024)
        warning = lp.check_prompt_budget(too_small)
        self.assertIn("507", warning)

    def test_prompt_budget_uses_the_measured_client_prompt(self):
        # A measured game prompt is much larger than the server's own default one.
        profile = lp.PROFILES["360p"].with_overrides(max_len=2048)
        self.assertIsNone(lp.check_prompt_budget(profile, prompt_tokens=895))
        warning = lp.check_prompt_budget(profile, prompt_tokens=2419)
        self.assertIn("507", warning)
        self.assertIn("2419", warning)

    def test_profiles_room_for_a_game_prompt_and_several_rounds(self):
        # 2419 tokens for the first reasoning-mode request of a real game prompt.
        for name in lp.ORDER:
            profile = lp.PROFILES[name]
            self.assertIsNone(lp.check_prompt_budget(profile, prompt_tokens=2419), name)
            self.assertGreaterEqual(profile.max_len, 2419, name)
            self.assertGreaterEqual(profile.reasoning_history_rounds, 1, name)

    def test_demand_grows_with_the_kv_cache(self):
        # 15.3 KiB per token: the KV cache holds only the 8 full-attention layers.
        small = lp.PROFILES["720p"].with_overrides(max_len=8192)
        big = lp.PROFILES["720p"]
        self.assertGreater(big.demand_mib, small.demand_mib)
        self.assertEqual(big.demand_mib - small.demand_mib,
                         round((big.max_len - small.max_len) * lp.KV_MIB_PER_TOKEN))

    def test_profiles_think_every_step(self):
        for name in lp.ORDER:
            self.assertEqual(lp.PROFILES[name].force_thinking_steps, 1, name)

    def test_image_token_estimates(self):
        self.assertEqual(lp.image_tokens("640x360"), 220)
        self.assertEqual(lp.image_tokens("1280x720"), 880)
        self.assertEqual(lp.image_tokens("320x192"), 60)

    def test_describe_mentions_the_client_frame_size(self):
        text = lp.describe(lp.PROFILES["360p"])
        self.assertIn("640x360", text)
        self.assertIn("MAX_LEN", text)


class ArtifactTests(unittest.TestCase):
    def _artifact(self, root: Path, *, quantized: bool = True, shard: bool = True) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        config = {"architectures": ["Qwen3_5ForConditionalGeneration"]}
        if quantized:
            config["sash_quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (root / "tokenizer.json").write_text("{}", encoding="utf-8")
        (root / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": 0},
             "weight_map": {"a": "model-00001-of-00001.safetensors",
                            "b": "model-00001-of-00001.safetensors"}}), encoding="utf-8")
        if shard:
            (root / "model-00001-of-00001.safetensors").write_bytes(b"")
        return root

    def test_accepts_a_converted_artifact(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            info = lp.validate_artifact(self._artifact(Path(tmp) / "int4"))
            self.assertEqual(info["tensors"], 2)
            self.assertEqual(info["shards"], 1)

    def test_rejects_a_bf16_checkpoint(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                lp.validate_artifact(self._artifact(Path(tmp) / "bf16", quantized=False))
            self.assertIn("not an int4 artifact", str(ctx.exception))

    def test_rejects_missing_shards_and_tokenizer(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                lp.validate_artifact(self._artifact(Path(tmp) / "cut", shard=False))
            self.assertIn("missing shard", str(ctx.exception))
            no_tokenizer = self._artifact(Path(tmp) / "no-tok")
            (no_tokenizer / "tokenizer.json").unlink()
            with self.assertRaises(ValueError) as ctx:
                lp.validate_artifact(no_tokenizer)
            self.assertIn("tokenizer.json", str(ctx.exception))

    def test_rejects_a_missing_directory(self):
        with self.assertRaises(ValueError):
            lp.validate_artifact(Path("does-not-exist"))


if __name__ == "__main__":
    unittest.main()
