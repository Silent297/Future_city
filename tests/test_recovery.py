import copy
import json
from pathlib import Path
import tempfile
import unittest

from c06.recovery import execute, inject, make_sim, preflight, run_episode, scenario_data, warmup, warmup_digest
from c06.mechanism import OfflineClient


class RecoveryContracts(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[1]
        self.base=json.loads((root/'scenarios/s3.json').read_text(encoding='utf-8'))
        self.data=scenario_data(self.base,0)

    def test_extension_does_not_change_source_scenario(self):
        before=copy.deepcopy(self.base); scenario_data(self.base,0)
        self.assertEqual(self.base,before)
        sim=make_sim(self.data,0); self.assertEqual(sim.scenario.rounds,8); self.assertEqual(len(sim.scenario.events),8)

    def test_all_development_and_formal_physical_gates(self):
        for seed in [0,21,22,23,24,25]:
            result=preflight(scenario_data(self.base,seed),seed)
            self.assertTrue(result['gates_passed']);self.assertGreater(result['pump_next_round_extra_depth'],0)

    def test_equal_warmup_and_strict_road_exposure(self):
        one=make_sim(self.data,0);two=make_sim(self.data,0);warmup(one);warmup(two)
        self.assertEqual(warmup_digest(one),warmup_digest(two))
        one.begin_round(2);self.assertTrue(one.reachable('M','D'))
        self.assertEqual(inject(one,'road')['realized_units'],2);self.assertFalse(one.reachable('M','D'))

    def test_pump_removes_one_active_unit_without_touching_free_pool(self):
        sim=make_sim(self.data,0);warmup(sim);sim.begin_round(2);free=sim.state.resources.pumps
        self.assertEqual(inject(sim,'pump')['realized_units'],1)
        self.assertEqual(free,sim.state.resources.pumps);self.assertFalse(sim.state.pump_deployments)

    def test_zero_exposure_is_rejected(self):
        sim=make_sim(self.data,0);warmup(sim);sim.begin_round(2);sim.state.road_closed['R21']=True
        with self.assertRaises(AssertionError):inject(sim,'road')
        sim.state.pump_deployments.clear()
        with self.assertRaises(AssertionError):inject(sim,'pump')

    def test_model_protocol_has_28_base_calls_and_no_warmup_calls(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder);job=dict(id='test',condition='MF',incident='demand',scenario='S3',seed=0)
            run_episode(job,self.data,path,OfflineClient(),True)
            es=[json.loads(l) for l in (path/'log.jsonl').read_text(encoding='utf-8').splitlines()]
            calls=[e for e in es if e['payload'].get('kind')=='model_call']
            self.assertEqual(len(calls),28);self.assertTrue(all(e['round']>=2 for e in calls))
            self.assertEqual(sum(e['event']=='round_end' for e in es),7)
            self.assertEqual(sum(e['event']=='warmup' for e in es),1)


if __name__=='__main__':unittest.main()
