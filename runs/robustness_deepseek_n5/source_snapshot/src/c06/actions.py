"""Action space, resource costs, authority and precondition validation.

Contract: design doc §4 and spec §3.2.  Execution order is fixed in
``EXECUTION_ORDER`` and honoured by :class:`c06.simulator.Simulator`.
"""
from __future__ import annotations

from typing import Callable

from .types import (
    ALLOWED_MODES,
    Action,
    ActionType,
    HospitalPower,
    Resources,
    Scenario,
    ShelterStatus,
    State,
    SubstationStatus,
    ValidationResult,
)

# Fixed execution order, spec §4 step 7.
EXECUTION_ORDER = [
    ActionType.ISSUE_ALERT.value,
    ActionType.REQUEST_SUPPORT.value,
    ActionType.POWER_CONTROL.value,
    ActionType.DEPLOY_PUMP.value,
    ActionType.ROAD_CONTROL.value,
    ActionType.REROUTE.value,
    ActionType.DISPATCH_RESCUE.value,
    ActionType.EVACUATE.value,
    ActionType.OPEN_SHELTER.value,
]

ORDER_INDEX = {a: i for i, a in enumerate(EXECUTION_ORDER)}
MAX_ACTIONS_PER_ROUND = 4
MAX_PROPOSALS_PER_AGENT = 2

# Authorities from design doc §4.  deploy_pump is administered by 应急 but
# 交通/能源 may bid for the shared pool; the proposal is attributed to the
# bidder and execution uses the shared pump pool.
ROLE_ALLOWED: dict[str, set[str]] = {
    "气象": {ActionType.ISSUE_ALERT.value, ActionType.REQUEST_SUPPORT.value},
    "交通": {
        ActionType.ROAD_CONTROL.value,
        ActionType.REROUTE.value,
        ActionType.DEPLOY_PUMP.value,
        ActionType.REQUEST_SUPPORT.value,
    },
    "能源": {
        ActionType.POWER_CONTROL.value,
        ActionType.DEPLOY_PUMP.value,
        ActionType.REQUEST_SUPPORT.value,
    },
    "应急": {
        ActionType.DEPLOY_PUMP.value,
        ActionType.EVACUATE.value,
        ActionType.OPEN_SHELTER.value,
        ActionType.DISPATCH_RESCUE.value,
        ActionType.REQUEST_SUPPORT.value,
    },
}

# dispatch_rescue chooses its fleet through an optional mode.  This is the one
# extension beyond spec §3.2's mode column (see report); invalid values are
# still rejected.
RESCUE_MODES = {"team", "ambulance"}

PUMP_DRAIN_PER_ROUND = 0.15
PUMP_ROUNDS = 2
SHELTER_SUPPLY_COST = 500
SHELTER_CAPACITY_GAIN = 500
SUPPORT_DELAY = 2
EVAC_PER_TEAM = 30
AMBULANCE_CAPACITY = 5


def is_legal_mode(action: str, mode: str | None) -> bool:
    if action == ActionType.DISPATCH_RESCUE.value:
        return mode is None or mode in RESCUE_MODES
    allowed = ALLOWED_MODES.get(action)
    if allowed is None:
        return mode is None
    return mode in allowed


def resource_requirements(action: Action) -> dict[str, int]:
    """Resources consumed by one action instance."""
    at = action.action
    n = max(1, int(action.amount))
    if at == ActionType.DEPLOY_PUMP.value:
        return {"pumps": n}
    if at == ActionType.ROAD_CONTROL.value:
        return {"traffic_units": n} if action.mode == "close" else {}
    if at == ActionType.EVACUATE.value:
        return {"rescue_teams": n}
    if at == ActionType.OPEN_SHELTER.value:
        return {"shelters": 1, "supplies": SHELTER_SUPPLY_COST}
    if at == ActionType.DISPATCH_RESCUE.value:
        return {"ambulances": n} if action.mode == "ambulance" else {"rescue_teams": n}
    if at == ActionType.POWER_CONTROL.value:
        return {"repair_crews": 1} if action.mode == "restore" else {}
    if at == ActionType.REQUEST_SUPPORT.value:
        return {"support_requests": 1}
    return {}


def check_resources(resources: Resources, action: Action) -> str:
    for key, need in resource_requirements(action).items():
        have = int(getattr(resources, key))
        if need > have:
            return f"insufficient {key}: need {need}, have {have}"
    return ""


def is_action_reachable_target(scenario: Scenario, action: Action) -> bool:
    return action.action in {
        ActionType.EVACUATE.value,
        ActionType.DISPATCH_RESCUE.value,
        ActionType.POWER_CONTROL.value,
    }


def _node(scenario: Scenario, nid: str | None):
    return scenario.node_map().get(nid or "")


def _edge(scenario: Scenario, eid: str | None):
    return scenario.edge_map().get(eid or "")


def validate_action(
    scenario: Scenario,
    state: State,
    action: Action,
    reachable: Callable[[str, str], bool] | None = None,
) -> ValidationResult:
    """Validate authority, mode, resources and per-action preconditions."""
    if action.action not in {a.value for a in ActionType}:
        return ValidationResult(False, f"unknown action {action.action!r}", action)
    if action.agent not in ROLE_ALLOWED:
        return ValidationResult(False, f"unknown role {action.agent!r}", action)
    if action.action not in ROLE_ALLOWED[action.agent]:
        return ValidationResult(False, f"{action.agent} may not execute {action.action}", action)
    if not is_legal_mode(action.action, action.mode):
        return ValidationResult(False, f"illegal mode {action.mode!r} for {action.action}", action)

    at = action.action
    target = action.target

    if at in {ActionType.ROAD_CONTROL.value, ActionType.REROUTE.value}:
        edge = _edge(scenario, target)
        if edge is None:
            return ValidationResult(False, f"unknown edge {target!r}", action)
        if at == ActionType.ROAD_CONTROL.value:
            closed = bool(state.road_closed.get(edge.id, False))
            if action.mode == "close" and closed:
                return ValidationResult(False, f"edge {edge.id} already closed", action)
            if action.mode == "open" and not closed:
                return ValidationResult(False, f"edge {edge.id} already open", action)
        if at == ActionType.REROUTE.value and not state.road_closed.get(edge.id, False):
            return ValidationResult(False, f"edge {edge.id} not closed; reroute unnecessary", action)
    elif at == ActionType.DEPLOY_PUMP.value:
        node = _node(scenario, target)
        if node is None or node.type.value not in {"district", "intersection", "pump"}:
            return ValidationResult(False, f"pump target {target!r} must be district/intersection/pump", action)
    elif at in {ActionType.EVACUATE.value, ActionType.DISPATCH_RESCUE.value, ActionType.OPEN_SHELTER.value}:
        node = _node(scenario, target)
        if node is None:
            return ValidationResult(False, f"unknown node {target!r}", action)
        if at == ActionType.OPEN_SHELTER.value and node.type.value != "shelter":
            return ValidationResult(False, f"{target} is not a shelter", action)
        if at == ActionType.EVACUATE.value and state.trapped.get(node.id, 0) <= 0:
            return ValidationResult(False, f"nobody trapped at {target}", action)
        if at == ActionType.OPEN_SHELTER.value:
            if state.shelter_status.get(node.id) != ShelterStatus.CLOSED:
                return ValidationResult(False, f"shelter {target} not closed", action)
        if at == ActionType.DISPATCH_RESCUE.value:
            has_trapped = state.trapped.get(node.id, 0) > 0
            if not has_trapped and node.type.value != "hospital" and state.patients <= 0:
                return ValidationResult(False, f"no rescue demand at {target}", action)
    elif at == ActionType.POWER_CONTROL.value:
        node = _node(scenario, target)
        if node is None or node.type.value not in {"hospital", "substation", "pump"}:
            return ValidationResult(False, f"power target {target!r} must be hospital/substation/pump", action)
        if action.mode == "generator" and node.type.value != "hospital":
            return ValidationResult(False, "generator mode only valid for hospitals", action)
        if action.mode == "restore":
            if node.type.value in {"hospital", "pump"}:
                grid_up = all(
                    st == SubstationStatus.ON for st in state.substation_status.values()
                )
                if not grid_up:
                    return ValidationResult(False, f"grid unavailable for {target} (substation down)", action)
            if node.type.value == "hospital":
                if state.hospital_power.get(node.id) == HospitalPower.GRID:
                    return ValidationResult(False, f"{target} already on grid", action)
            elif node.type.value == "substation":
                if state.substation_status.get(node.id) != SubstationStatus.TRIPPED:
                    return ValidationResult(False, f"{target} not tripped", action)
            elif node.type.value == "pump":
                if state.pump_powered.get(node.id, True):
                    return ValidationResult(False, f"{target} already powered", action)
        if action.mode in {"cut", "generator"} and node.type.value == "substation" and action.mode == "generator":
            return ValidationResult(False, f"generator not applicable to {target}", action)
    elif at == ActionType.REQUEST_SUPPORT.value:
        if state.resources.support_requests <= 0:
            return ValidationResult(False, "no support quota left", action)
    elif at == ActionType.ISSUE_ALERT.value:
        if state.alert_level >= 3:
            return ValidationResult(False, "alert already at maximum", action)

    if action.amount < 1:
        return ValidationResult(False, "amount must be >= 1", action)
    if action.amount > 4:
        return ValidationResult(False, "amount too large (max 4)", action)

    res_err = check_resources(state.resources, action)
    if res_err:
        return ValidationResult(False, res_err, action)

    if reachable is not None and is_action_reachable_target(scenario, action):
        from .simulator import DEPOT  # local import avoids a module cycle

        origin = DEPOT.get(action.agent, "M")
        if action.action == ActionType.POWER_CONTROL.value and action.mode != "restore":
            return ValidationResult(True, "", action)
        if not reachable(origin, target or ""):
            return ValidationResult(False, f"target {target} not reachable from {origin}", action)

    return ValidationResult(True, "", action)