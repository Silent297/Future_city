import copy
import json
from pathlib import Path
import tempfile
import unittest

from c06.decision import validate_plan
from c06.mechanism import OfflineClient, labeled_catalog
from c06.robustness import (MASKS, generate_variant, masked_view, projected_loss,
                            run_episode, safe_selection, search_selection)
from c06.scenarios import load_scenario
from c06.simulator import Simulator
from c06.types import Event, Role


class RobustnessContracts(unittest.TestCase):
    def setUp(self):
        self.base = Path(__file__).resolve().parents[1]
        self.data = json.loads((self.base / "scenarios/s3.json").read_text(encoding="utf-8"))
        self.sim = Simulator(load_scenario(self.base / "scenarios/s3.json"), 0)
        self.sim.begin_round(2)

    def test_variants_are_deterministic_distinct_and_do_not_mutate_base(self):
        initial = copy.deepcopy(self.data)
        self.assertEqual(generate_variant(self.data, 11), generate_variant(self.data, 11))
        self.assertNotEqual(generate_variant(self.data, 0), generate_variant(self.data, 11))
        self.assertEqual(self.data, initial)

    def test_masks_remove_shared_fields_but_keep_private_channel(self):
        for role in Role:
            full = masked_view(self.sim, role.value, 0)
            for mask in MASKS.values():
                masked = masked_view(self.sim, role.value, 0, mask)
                self.assertEqual(full["private"], masked["private"])
                self.assertEqual(full["common"], masked["common"])
                self.assertNotEqual(full["shared"], masked["shared"])
            self.assertIn("repair_rounds_left", full["shared"])
        self.assertNotIn("trapped", masked_view(self.sim, "交通", 0, "trapped")["shared"]["state"])

    def test_projected_score_does_not_peek_future_scripted_shocks(self):
        forecast = [{"round": 3, "rain_mm_h": 30}, {"round": 4, "rain_mm_h": 20}]
        expected = projected_loss(self.sim, [], forecast)
        self.sim.scenario.events = [Event(round=3, rain=10000, trip_substations=["SS1"], trapped_new={"A": 99999})]
        self.assertEqual(expected, projected_loss(self.sim, [], forecast))

    def test_safe_and_search_are_feasible_and_do_not_mutate_live_state(self):
        before = self.sim.snapshot()
        safe = safe_selection(self.sim)
        self.assertTrue(all(a.mode != "cut" for a in safe))
        self.assertEqual(validate_plan(self.sim, safe), [])
        selected, diagnostics = search_selection(self.sim, labeled_catalog(self.sim), 0)
        self.assertEqual(validate_plan(self.sim, selected), [])
        self.assertLessEqual(len(selected), 4)
        self.assertGreater(diagnostics["search_evaluations"], 0)
        self.assertEqual(before, self.sim.snapshot())

    def test_multirole_and_staged_single_have_same_base_call_count(self):
        for condition, expected in [("MULTI", 25), ("SINGLE5", 25), ("SINGLE1", 5)]:
            with self.subTest(condition=condition), tempfile.TemporaryDirectory() as folder:
                out = Path(folder)
                run_episode(generate_variant(self.data, 0), condition, 0, out, OfflineClient(), True)
                events = [json.loads(l) for l in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
                base_calls = [e for e in events if e["payload"].get("kind") == "model_call" and e["payload"]["attempt"] == 0]
                self.assertEqual(len(base_calls), expected)


if __name__ == "__main__":
    unittest.main()
