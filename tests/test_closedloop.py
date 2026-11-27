import copy
import json
from pathlib import Path
import tempfile
import unittest

from c06.closedloop import (candidate_search, decision_world, inject_incident,
                            pressure_variant, run_episode)
from c06.decision import validate_plan
from c06.llm import LLMResponse
from c06.mechanism import OfflineClient, labeled_catalog, rule_proposals
from c06.scenarios import parse_scenario
from c06.simulator import Simulator


class CountingClient(OfflineClient):
    def chat(self, messages):
        response = super().chat(messages)
        return LLMResponse(response.text, tokens_in=10, tokens_out=3, model="mock")


class ClosedLoopContracts(unittest.TestCase):
    def setUp(self):
        self.base = Path(__file__).resolve().parents[1]
        self.data = json.loads((self.base / "scenarios/s3.json").read_text(encoding="utf-8"))

    def test_pressure_center_is_exactly_base_variant(self):
        from c06.robustness import generate_variant
        self.assertEqual(pressure_variant(self.data, 0), generate_variant(self.data, 0))
        initial = copy.deepcopy(self.data)
        pressure_variant(self.data, 0, 0, 2)
        self.assertEqual(initial, self.data)

    def test_incidents_are_explicit_and_realized_magnitudes_recorded(self):
        sim = Simulator(parse_scenario(self.data), 0)
        sim.begin_round(3)
        before = sim.state.trapped["D"]
        self.assertEqual(inject_incident(sim, "demand")["realized_units"], 90)
        self.assertEqual(sim.state.trapped["D"], before + 90)
        result = inject_incident(sim, "pump")
        self.assertGreaterEqual(result["realized_units"], 0)
        self.assertEqual(sim.state.resources.pumps, 0)
        self.assertFalse(sim.state.pump_deployments)
        inject_incident(sim, "road")
        self.assertFalse(sim.road_passable()["R4"])

    def test_candidate_search_never_invents_actions_or_mutates_world(self):
        sim = Simulator(parse_scenario(self.data), 0)
        sim.begin_round(1)
        before = decision_world(sim, 0)
        proposals = rule_proposals(sim, labeled_catalog(sim))
        selected, _ = candidate_search(sim, proposals, 0)
        self.assertTrue(all(any(a is p for p in proposals) for a in selected))
        self.assertEqual(validate_plan(sim, selected), [])
        self.assertEqual(before, decision_world(sim, 0))

    def test_forks_reuse_actual_prefix_and_do_not_double_charge_calls(self):
        data = pressure_variant(self.data, 0)
        prefix_job = dict(id="prefix-S3-MF-0", experiment="prefix", scenario="S3", condition="MF", seed=0)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_episode(prefix_job, data, root / "prefix", CountingClient(), True)
            events = [json.loads(l) for l in (root / "prefix/log.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(sum(e["payload"].get("kind") == "model_call" for e in events), 8)
            expected = next(e["payload"]["state_after"] for e in events if e["event"] == "round_end" and e["round"] == 2)
            for kind in ["none", "demand"]:
                job = dict(id=f"shock-{kind}-MF-0", experiment="shock", scenario="S3", condition="MF", seed=0,
                           incident=kind, prefix_id=prefix_job["id"])
                run_episode(job, data, root / kind, CountingClient(), True, root / "prefix")
                es = [json.loads(l) for l in (root / kind / "log.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(next(e["payload"]["state_after"] for e in es if e["event"] == "round_end" and e["round"] == 2), expected)
                calls = [e for e in es if e["payload"].get("kind") == "model_call"]
                self.assertEqual(len(calls), 12)
                self.assertTrue(all(e["round"] >= 3 for e in calls))
                end = next(e["payload"] for e in es if e["event"] == "episode_end")
                self.assertEqual(end["charged_tokens"], 12 * 13)
                self.assertEqual(end["trajectory_tokens_including_reused_prefix"], 20 * 13)
            core = dict(id="core-S3-MF-0", experiment="core", scenario="S3", condition="MF", seed=0,
                        prefix_id=prefix_job["id"])
            run_episode(core, data, root / "core", CountingClient(), True, root / "prefix")
            core_events = [json.loads(l) for l in (root / "core/log.jsonl").read_text(encoding="utf-8").splitlines()]
            none_events = [json.loads(l) for l in (root / "none/log.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([e["payload"]["messages"] for e in core_events if e["payload"].get("kind") == "model_call"],
                             [e["payload"]["messages"] for e in none_events if e["payload"].get("kind") == "model_call"])


if __name__ == "__main__":
    unittest.main()
