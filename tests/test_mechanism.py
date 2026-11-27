import copy
import json
from pathlib import Path
import tempfile
import unittest

from c06.analysis import verify_metrics
from c06.decision import validate_plan
from c06.mechanism import (CONDITIONS, OfflineClient, fixed_selection, labeled_catalog,
                           role_view, rule_proposals, run_episode)
from c06.protocol import rule_policy
from c06.runner import append_metrics
from c06.scenarios import load_scenario
from c06.simulator import Simulator
from c06.types import HospitalPower, Role


class MechanismContracts(unittest.TestCase):
    def setUp(self):
        self.sim = Simulator(load_scenario("S3"), 0)
        self.sim.begin_round(1)

    def test_sharing_only_adds_cross_department_world(self):
        for role in Role:
            local = role_view(self.sim, role.value, 0, False)
            shared = role_view(self.sim, role.value, 0, True)
            self.assertIsNone(local["shared"])
            self.assertEqual(local["private"], shared["private"])
            self.assertEqual(local["common"], shared["common"])
            self.assertIn("state", shared["shared"])
            self.assertNotIn("state", local["common"])
        traffic = role_view(self.sim, Role.TRAFFIC.value, 0, False)
        self.sim.state.hospital_power["H"] = HospitalPower.OFF
        self.assertEqual(traffic, role_view(self.sim, Role.TRAFFIC.value, 0, False))

    def test_role_ids_do_not_encode_foreign_catalog_lengths(self):
        first = labeled_catalog(self.sim)
        self.sim.state.resources.repair_crews = 0
        second = labeled_catalog(self.sim)
        for role in [Role.TRAFFIC.value, Role.METEOROLOGY.value]:
            self.assertEqual([(a.key(), a.proposal_id) for a in first if a.agent == role],
                             [(a.key(), a.proposal_id) for a in second if a.agent == role])

    def test_rule_candidates_preserve_default_policy_and_are_canonical(self):
        all_rules = rule_policy(self.sim, candidate_limit=None)
        self.assertEqual([a.key() for a in rule_policy(self.sim)], [a.key() for a in all_rules[:4]])
        catalog = labeled_catalog(self.sim)
        proposals = rule_proposals(self.sim, catalog)
        self.assertEqual(len({a.key() for a in proposals}), len(proposals))
        for role in Role:
            self.assertLessEqual(sum(a.agent == role.value for a in proposals), 2)
        self.assertTrue(all(any(a is c for c in catalog) for a in proposals))

    def test_fixed_allocation_is_feasible_and_preserves_proposals(self):
        proposals = labeled_catalog(self.sim)
        selected, skipped = fixed_selection(self.sim, proposals)
        self.assertLessEqual(len(selected), 4)
        self.assertEqual(validate_plan(self.sim, selected), [])
        self.assertEqual(len(selected) + len(skipped), len(proposals))
        self.assertTrue(all(any(a is c for c in proposals) for a in selected))

    def test_all_six_arms_finish_and_replay_with_visibility_contract(self):
        for condition, (shared, _, _) in CONDITIONS.items():
            with self.subTest(condition=condition), tempfile.TemporaryDirectory() as folder:
                out = Path(folder)
                row = run_episode(load_scenario("S3"), condition, 0, out, OfflineClient(), True)
                append_metrics(out / "metrics.csv", [row], fresh=True)
                self.assertEqual(verify_metrics(out), (True, []))
                events = [json.loads(l) for l in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
                for e in events:
                    if e["payload"].get("kind") == "model_call" and e["agent"] != "coordinator":
                        p = json.loads(e["payload"]["messages"][1]["content"])
                        self.assertNotIn("world", p)
                        self.assertEqual(p["view"]["shared"] is not None, shared)


if __name__ == "__main__":
    unittest.main()
