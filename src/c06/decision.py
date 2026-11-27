"""Explicit model contracts and sequential action-plan validation for revision v2."""
from __future__ import annotations

import copy
from dataclasses import asdict

from .actions import ORDER_INDEX, ROLE_ALLOWED, validate_action
from .simulator import DEPOT, LOSS_WEIGHTS
from .types import Action


def world_description(sim) -> dict:
    return {
        "nodes": [asdict(node) | {"type": node.type.value} for node in sim.scenario.nodes],
        "edges": [asdict(edge) for edge in sim.scenario.edges],
        "depots": DEPOT,
        "rounds_total": sim.scenario.rounds,
        "rounds_remaining": sim.scenario.rounds - sim.state.round + 1,
        "state": sim.snapshot(),
        "repair_rounds_left": dict(sim.state.substation_repair_left),
        "generator_rounds_left": dict(sim.state.generator_left),
        "battery_rounds_left": dict(sim.state.battery_left),
        "loss_weights": LOSS_WEIGHTS,
        "rules": [
            "每轮最多4项动作，允许少于4项或空方案。amount为1到4。",
            "执行顺序：预警、支援、电力、泵车、道路管制、绕行、救援、转移、避难所。",
            "每项执行后更新状态和资源，再校验下一项。不存在自动护送或单车道模式。",
            "泵车只投district/intersection/pump节点，每台每轮排水0.15米，持续2轮。",
            "泵车、救援队、救护车、管制队和抢修队按有限任务额度扣减，不自动返还。",
            "道路实际可通行由积水和封路共同决定，开路不能消除积水。",
            "restore变电站启动2轮抢修，泵站或医院restore必须等变电站已恢复。",
            "generator只适用于医院，恢复3轮发电机额度。",
            "dispatch_rescue的team/ambulance与evacuate需从部门基地可达目标。",
            "evacuate必须有已开放避难所容量，open_shelter需500物资和1个避难所额度，下一轮开放。",
            "救援队每次最多转移30人，救护车每次5人。",
            "request_support消耗1次额度，2轮后增加泵车1、救援队1、物资200。",
            "issue_alert将预警增加amount，上限3；当前轮末期请求延迟支援可能无法在局内到达。",
            "不可把多目标拼接为一个target；道路用edge.id，设施和居民区用node.id。",
        ],
    }


def validate_plan(sim, actions: list[Action]) -> list[str]:
    if len(actions) > 4:
        return ["plan exceeds four actions"]
    if len({action.key() for action in actions}) != len(actions):
        return ["duplicate actions"]
    trial = copy.deepcopy(sim)
    errors = []
    for action in sorted(actions, key=lambda a: ORDER_INDEX.get(a.action, 99)):
        valid = validate_action(trial.scenario, trial.state, action, trial.reachable)
        if not valid.ok:
            errors.append(f"{action.key()}: {valid.reason}")
            continue
        result = trial.execute_action(action)
        if not result.ok:
            errors.append(f"{action.key()}: {result.detail}")
    return errors


def action_catalog(sim, role=None) -> list[Action]:
    """Expose the same current feasibility tool to every decision architecture."""
    out = []
    for agent, allowed in ROLE_ALLOWED.items():
        if role is not None and agent != role:
            continue
        for name in sorted(allowed):
            modes = {
                "road_control": ["close", "open"],
                "power_control": ["cut", "restore", "generator"],
                "dispatch_rescue": ["team", "ambulance"],
            }.get(name, [None])
            targets = list(sim.nodes)
            if name in {"road_control", "reroute"}:
                targets = list(sim.edges)
            elif name in {"request_support", "issue_alert"}:
                targets = [None]
            amounts = range(1, 5) if name in {"deploy_pump", "dispatch_rescue", "evacuate", "issue_alert"} else [1]
            for target in targets:
                for mode in modes:
                    for amount in amounts:
                        action = Action(agent, name, target, mode, amount)
                        valid = validate_action(sim.scenario, sim.state, action, sim.reachable)
                        if not valid.ok:
                            continue
                        trial = copy.deepcopy(sim)
                        result = trial.execute_action(action)
                        if not result.ok or trial.snapshot() == sim.snapshot():
                            continue
                        action.proposal_id = f"r{sim.state.round}-a{len(out)}"
                        out.append(action)
    return out


def select_proposal_ids(data: dict, proposals: list[Action], limit=4) -> list[Action]:
    ids = data.get("selected_ids")
    if not isinstance(ids, list) or len(ids) > limit or any(not isinstance(x, str) for x in ids):
        raise ValueError(f"selected_ids must be an array of at most {limit} proposal IDs")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate selected proposal IDs")
    lookup = {action.proposal_id: action for action in proposals}
    unknown = [proposal_id for proposal_id in ids if proposal_id not in lookup]
    if unknown:
        raise ValueError(f"unknown proposal IDs: {unknown}; allowed IDs: {list(lookup)}")
    return [lookup[proposal_id] for proposal_id in ids]
