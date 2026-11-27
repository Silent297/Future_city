"""Regressions for canonical proposal selection and executable joint decisions."""
import json
import sys
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c06.decision import action_catalog, select_proposal_ids, validate_plan, world_description
from c06.revised import ModelDecision
from c06.scenarios import load_scenario
from c06.simulator import Simulator
from c06.types import Action
from c06 import runner, analysis
from c06.llm import LLMError
sys.path.insert(0, str(ROOT / "tools"))
from analyze_formal import stratified_paired_ci


class RevisionContract(unittest.TestCase):
    def setUp(self):
        self.sim = Simulator(load_scenario("S3"))
        self.action = Action("能源", "power_control", "H", "generator", proposal_id="energy-1")

    def test_id_preserves_mode_and_original_object(self):
        selected = select_proposal_ids({"selected_ids": ["energy-1"]}, [self.action])
        self.assertIs(selected[0], self.action)
        self.assertEqual(selected[0].mode, "generator")

    def test_pooled_resampling_keeps_fixed_scenario_weights(self):
        mean, low, high = stratified_paired_ci([[-.1]*5, [.1]*5, [.3]*5], n_boot=100)
        self.assertAlmostEqual(mean, .1)
        self.assertAlmostEqual(low, .1)
        self.assertAlmostEqual(high, .1)

    def test_unknown_and_duplicate_ids_are_rejected(self):
        for ids in (["missing"], ["energy-1", "energy-1"]):
            with self.assertRaises(ValueError):
                select_proposal_ids({"selected_ids": ids}, [self.action])

    def test_legitimate_empty_selection(self):
        self.assertEqual(select_proposal_ids({"selected_ids": []}, [self.action]), [])

    def test_empty_department_catalog(self):
        self.sim.state.alert_level = 3
        self.sim.state.resources.support_requests = 0
        self.assertEqual(action_catalog(self.sim, "气象"), [])

    def test_catalog_ids_are_ascii_and_actions_are_executable(self):
        self.sim.begin_round(1)
        catalog = action_catalog(self.sim)
        self.assertTrue(catalog)
        self.assertTrue(all(a.proposal_id.isascii() for a in catalog))
        self.assertTrue(all(not validate_plan(self.sim, [a]) for a in catalog))

    def test_joint_resource_overdraw_is_rejected(self):
        actions = [Action("应急", "deploy_pump", "A", amount=2),
                   Action("交通", "deploy_pump", "B", amount=2)]
        self.assertTrue(validate_plan(self.sim, actions))
        self.assertEqual(self.sim.state.resources.pumps, 3)

    def test_valid_plan_does_not_mutate_state(self):
        self.assertEqual(validate_plan(self.sim, [self.action]), [])
        self.assertEqual(self.sim.state.generator_left["H"], 3)

    def test_world_contains_topology_and_countdowns(self):
        world = world_description(self.sim)
        self.assertEqual(len(world["nodes"]), 12)
        self.assertEqual(len(world["edges"]), 23)
        self.assertIn("repair_rounds_left", world)
        self.assertIn("source", world["edges"][0])
        json.dumps(world)

    def test_invalid_model_selection_is_corrected_and_counted(self):
        class Client:
            def __init__(self):
                self.outputs = iter(['{"selected_ids":["missing"]}', '{"selected_ids":["energy-1"]}'])

            def chat(self, messages):
                return SimpleNamespace(text=next(self.outputs), tokens_in=10,
                                       tokens_out=5, latency_ms=1, model="fake")

        class Logger:
            def __init__(self):
                self.events = []

            def log(self, *args):
                self.events.append(args)

        logger = Logger()
        model = ModelDecision(Client(), logger)
        selected = model.ask(self.sim, "coordinator", "choose", {},
                             lambda data: select_proposal_ids(data, [self.action]))
        self.assertIs(selected[0], self.action)
        self.assertEqual((model.calls, model.corrections, len(logger.events)), (2, 1, 2))

    def test_v2_entrypoint_logs_and_replays(self):
        with tempfile.TemporaryDirectory() as folder:
            code = runner.main([
                "--protocol-version", "v2", "--scenario", "S3",
                "--conditions", "R,S,M2,M3", "--mock-llm", "--out", folder,
            ])
            self.assertEqual(code, 0)
            self.assertEqual(analysis.verify_metrics(Path(folder)), (True, []))
            events = [json.loads(line) for line in (Path(folder) / "log.jsonl").read_text(encoding="utf-8").splitlines()]
            ends = [e for e in events if e["event"] == "episode_end"]
            self.assertEqual(len(ends), 4)
            self.assertTrue(all(e["payload"]["protocol_version"] == "v2" for e in ends))

    def test_semantic_failure_records_empty_decision_and_all_usage(self):
        logger = SimpleNamespace(log=lambda *args: events.append(args))
        events = []
        client = SimpleNamespace(chat=lambda messages: SimpleNamespace(
            text='{"selected_ids":["invalid"]}', tokens_in=10,
            tokens_out=3, latency_ms=1, model="fake"))
        model = ModelDecision(client, logger, failure_policy="empty")
        result = model.ask(self.sim, "S", "choose", {},
                           lambda data: select_proposal_ids(data, [self.action]))
        self.assertEqual(result, [])
        self.assertEqual((model.calls, model.failures, model.tokens_in, model.tokens_out), (2, 1, 20, 6))
        self.assertEqual(events[-1][3]["kind"], "decision_failure")

    def test_transport_failure_is_not_scored_as_empty_model_decision(self):
        client = SimpleNamespace(chat=Mock(side_effect=LLMError("network")))
        logger = SimpleNamespace(log=lambda *args: None)
        with self.assertRaises(LLMError):
            ModelDecision(client, logger, "empty").ask(self.sim, "S", "choose", {}, lambda data: [])

    def test_episode_finishes_and_replays_after_semantic_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            client = SimpleNamespace(model="fake", chat=lambda messages: SimpleNamespace(
                text='{"selected_ids":["invalid"]}', tokens_in=10,
                tokens_out=3, latency_ms=1, model="fake"))
            cfg = runner.EpisodeConfig(
                load_scenario("S3"), "S", 0, Path(folder),
                SimpleNamespace(client=client), None, None,
                model_name="fake", protocol_version="v2", decision_failure="empty",
            )
            row = runner.run_episode(cfg)
            runner.append_metrics(Path(folder)/"metrics.csv", [row], fresh=True)
            self.assertEqual(analysis.verify_metrics(Path(folder)), (True, []))
            events = [json.loads(line) for line in (Path(folder)/"log.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(events[-1]["payload"]["decision_failures"], 5)
            self.assertEqual(row["tokens_in"], 100)
            self.assertEqual(row["tokens_out"], 30)


if __name__ == "__main__":
    unittest.main()
