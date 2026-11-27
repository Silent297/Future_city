"""Acceptance tests T1-T7 from C06/spec.md §9.

Run from C06/:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c06 import analysis, runner  # noqa: E402
from c06.actions import validate_action  # noqa: E402
from c06.agents import parse_proposals  # noqa: E402
from c06.protocol import detect_conflicts  # noqa: E402
from c06.scenarios import ScenarioError, load_all, load_scenario, parse_scenario  # noqa: E402
from c06.simulator import Simulator  # noqa: E402
from c06.types import Action, Conflict, ConflictType, NodeType  # noqa: E402

SCHEMA_KEYS = {
    "ts",
    "episode_id",
    "condition",
    "scenario",
    "seed",
    "round",
    "agent",
    "event",
    "payload",
    "tokens_in",
    "tokens_out",
    "latency_ms",
    "model",
    "prompt_hash",
}


def read_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class T1ScenarioContract(unittest.TestCase):
    def test_all_scenarios_load_and_validate(self):
        scenarios = load_all()
        self.assertEqual(set(scenarios), {"S1", "S2", "S3"})
        for sid, sc in scenarios.items():
            self.assertEqual(sc.rounds, 5)
            self.assertGreaterEqual(len(sc.nodes), 12)
            self.assertTrue(20 <= len(sc.edges) <= 25)
            types = {n.type for n in sc.nodes}
            for required in (
                NodeType.DISTRICT,
                NodeType.HOSPITAL,
                NodeType.SUBSTATION,
                NodeType.PUMP,
                NodeType.SHELTER,
            ):
                self.assertIn(required, types, sid)
            self.assertGreaterEqual(len(sc.designed_conflicts), 2)
            self.assertEqual({e.round for e in sc.events}, {1, 2, 3, 4, 5})
            for n in sc.nodes:
                self.assertTrue(n.id and n.name and n.type)
            for e in sc.edges:
                self.assertTrue(e.id and e.source and e.target)
                self.assertIn(e.source, {n.id for n in sc.nodes})
                self.assertIn(e.target, {n.id for n in sc.nodes})

    def test_missing_field_is_rejected(self):
        data = json.loads((ROOT / "scenarios" / "s1.json").read_text(encoding="utf-8"))
        del data["nodes"][0]["drainage"]
        with self.assertRaises(ScenarioError):
            parse_scenario(data)

    def test_too_few_nodes_is_rejected(self):
        data = json.loads((ROOT / "scenarios" / "s1.json").read_text(encoding="utf-8"))
        data["nodes"] = [n for n in data["nodes"] if n["id"] != "M"]
        with self.assertRaises(ScenarioError):
            parse_scenario(data)


class T2RuleBaseline(unittest.TestCase):
    def test_r_episodes_produce_complete_logs_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            code = runner.main(["--all", "--condition", "R", "--seed", "0", "--out", str(out)])
            self.assertEqual(code, 0)
            log = read_log(out / "log.jsonl")
            for row in log:
                self.assertTrue(SCHEMA_KEYS.issubset(row.keys()), row.keys())
            events = {row["event"] for row in log}
            for required in {"episode_start", "observation", "proposal", "action", "round_end", "episode_end"}:
                self.assertIn(required, events)
            with (out / "metrics.csv").open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 3)
            self.assertEqual(list(rows[0].keys()), runner.METRIC_FIELDS)
            self.assertEqual({r["episode_id"] for r in rows}, {"S1-R-0", "S2-R-0", "S3-R-0"})
            for r in rows:
                self.assertGreaterEqual(float(r["loss"]), 0.0)
                self.assertLessEqual(float(r["loss"]), 1.0)


class T3ActionValidation(unittest.TestCase):
    def setUp(self):
        self.sc = load_scenario("S1")
        self.sim = Simulator(self.sc, seed=0)
        self.sim.begin_round(1)
        self.sim.state.trapped["D"] = 10

    def test_over_resource(self):
        self.sim.state.resources.pumps = 0
        vr = validate_action(self.sc, self.sim.state, Action("应急", "deploy_pump", "D"))
        self.assertFalse(vr.ok)
        self.assertIn("insufficient pumps", vr.reason)

    def test_unauthorized_role(self):
        vr = validate_action(self.sc, self.sim.state, Action("气象", "road_control", "R1", "close"))
        self.assertFalse(vr.ok)
        self.assertIn("may not execute", vr.reason)

    def test_unreachable_target(self):
        for eid in self.sim.edges:
            self.sim.state.road_closed[eid] = True
        vr = validate_action(self.sc, self.sim.state, Action("应急", "dispatch_rescue", "D"), self.sim.reachable)
        self.assertFalse(vr.ok)
        self.assertIn("not reachable", vr.reason)

    def test_illegal_mode(self):
        vr = validate_action(self.sc, self.sim.state, Action("交通", "road_control", "R1", "sideways"))
        self.assertFalse(vr.ok)
        self.assertIn("illegal mode", vr.reason)
        vr2 = validate_action(self.sc, self.sim.state, Action("能源", "power_control", "SS1", "generator"))
        self.assertFalse(vr2.ok)

    def test_unknown_target(self):
        vr = validate_action(self.sc, self.sim.state, Action("交通", "road_control", "NOPE", "close"))
        self.assertFalse(vr.ok)


class T4ConflictDetectionS3Round3(unittest.TestCase):
    def test_close_r2_vs_repair_vs_ambulance(self):
        sc = load_scenario("S3")
        sim = Simulator(sc, seed=0)
        for rnd in range(1, 4):
            sim.begin_round(rnd)
            sim.end_round()
        proposals = [
            Action(agent="交通", action="road_control", target="R2", mode="close", amount=1),
            Action(agent="能源", action="power_control", target="SS1", mode="restore", amount=1),
            Action(agent="应急", action="dispatch_rescue", target="D", mode="ambulance", amount=1),
        ]
        conflicts = detect_conflicts(sc, sim, proposals, None, 3)
        self.assertGreaterEqual(len(conflicts), 1)
        reach = [c for c in conflicts if c.type.value == "reachability"]
        self.assertTrue(reach, [c.description for c in conflicts])
        self.assertTrue(any("R2" in c.description and "SS1" in c.description for c in reach))
        self.assertTrue(all(c.conflict_id.startswith("c-3-") for c in conflicts))


class T5MockLLMAgents(unittest.TestCase):
    def test_mock_conditions_run_and_json_parses(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            code = runner.main(
                [
                    "--scenario",
                    "S1",
                    "--conditions",
                    "S,M1,M2,M3",
                    "--seed",
                    "0",
                    "--out",
                    str(out),
                    "--mock-llm",
                ]
            )
            self.assertEqual(code, 0)
            log = read_log(out / "log.jsonl")
            proposals = [r for r in log if r["event"] == "proposal"]
            self.assertGreaterEqual(len(proposals), 4)
            for row in proposals:
                payload = row["payload"]
                acts = payload.get("proposals", [])
                self.assertIsInstance(acts, list)
                for item in acts:
                    self.assertIn("action", item)
                    self.assertIn("agent", item)
            self.assertTrue(any(r["event"] == "message" for r in log))
            self.assertTrue(any(r["event"] == "conflict" for r in log))
            with (out / "metrics.csv").open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual({r["condition"] for r in rows}, {"S", "M1", "M2", "M3"})

    def test_text_parser(self):
        text = json.dumps(
            {
                "proposals": [
                    {"agent": "交通", "action": "road_control", "target": "R1", "mode": "close", "amount": 1}
                ]
            },
            ensure_ascii=False,
        )
        acts = parse_proposals(text, "交通")
        self.assertEqual(len(acts), 1)
        self.assertEqual(acts[0].action, "road_control")


class T6Determinism(unittest.TestCase):
    def test_same_actions_give_identical_state(self):
        def run_once():
            sc = load_scenario("S2")
            sim = Simulator(sc, seed=0)
            snapshots = []
            actions = [
                Action("应急", "open_shelter", "S1"),
                Action("应急", "dispatch_rescue", "D"),
                Action("交通", "road_control", "U", "close"),
                Action("能源", "power_control", "SS1", "restore"),
            ]
            for rnd in range(1, sc.rounds + 1):
                sim.begin_round(rnd)
                sim.execute_actions(actions)
                sim.end_round()
                snapshots.append(sim.snapshot())
            return snapshots, sim.metrics()

        a, ma = run_once()
        b, mb = run_once()
        self.assertEqual(a, b)
        self.assertEqual(ma, mb)


class T7MetricRecomputation(unittest.TestCase):
    def test_recompute_matches_metrics_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            runner.main(["--all", "--condition", "R", "--seed", "0", "--out", str(out)])
            ok, problems = analysis.verify_metrics(out)
            self.assertTrue(ok, problems[:5])
            replay = analysis.recompute_metrics(out)
            original = analysis.load_metrics(out)
            self.assertEqual(list(replay.columns), analysis.METRIC_FIELDS)
            merged = original.merge(replay, on="episode_id", suffixes=("_o", "_r"))
            for _, row in merged.iterrows():
                self.assertAlmostEqual(float(row["loss_o"]), float(row["loss_r"]), places=6)
                self.assertAlmostEqual(
                    float(row["critical_outage_rounds_o"]),
                    float(row["critical_outage_rounds_r"]),
                    places=6,
                )
                self.assertEqual(int(row["conflicts_o"]), int(row["conflicts_r"]))


class ExecutionConflictRegression(unittest.TestCase):
    def test_unexecuted_negotiated_action_is_unresolved(self):
        sim = Simulator(load_scenario("S3"))
        repair = Action("能源", "power_control", "SS1", "restore")
        conflict = Conflict(
            "c-1", 1, ConflictType.REACHABILITY, [repair],
            "historical road closure", resolved=True,
        )
        resolved, _ = runner.evaluate_conflicts([conflict], [], sim)
        self.assertEqual(resolved, 0)
        self.assertFalse(conflict.resolved)

    def test_closure_alone_does_not_resolve_repair_access(self):
        sim = Simulator(load_scenario("S3"))
        closure = Action("交通", "road_control", "R2", "close")
        repair = Action("能源", "power_control", "SS1", "restore")
        conflict = Conflict(
            "c-1", 1, ConflictType.REACHABILITY, [closure, repair],
            "closure versus repair", resolved=True,
        )
        resolved, _ = runner.evaluate_conflicts([conflict], [closure], sim)
        self.assertEqual(resolved, 0)
        self.assertFalse(conflict.resolved)


if __name__ == "__main__":
    unittest.main()
