"""Coordination protocols: rule baseline, conflict detection, arbitration.

Conditions (spec §5):
- R  : rule policy, full information
- M1 : first-come, no arbitration
- M2 : coordinator selects from proposals, no negotiation
- M3 : structured negotiation (<=2 rounds) then coordinator
- M4 : coordinator with local summaries (handled by the runner's context)
"""
from __future__ import annotations

from typing import Callable, Iterable

import networkx as nx

from .actions import (
    MAX_ACTIONS_PER_ROUND,
    ROLE_ALLOWED,
    resource_requirements,
    validate_action,
)
from .simulator import DEPOT, ROAD_DEPTH_LIMIT, UNDERPASS_DEPTH_LIMIT, SUBSTATION_TRIP_DEPTH, Simulator
from .types import (
    Action,
    ActionType,
    Conflict,
    ConflictType,
    NodeType,
    Role,
    Scenario,
    State,
)

OBS_DEPTH_THRESHOLD = 0.20
ROUTE_DISRUPTION_FACTOR = 1.25
ROLE_RANK = {"应急": 0, "交通": 1, "能源": 2, "气象": 3}

ACTION_PRIORITY = {
    ActionType.DISPATCH_RESCUE.value: 4,
    ActionType.EVACUATE.value: 4,
    ActionType.ISSUE_ALERT.value: 4,
    ActionType.POWER_CONTROL.value: 3,
    ActionType.DEPLOY_PUMP.value: 3,
    ActionType.OPEN_SHELTER.value: 3,
    ActionType.ROAD_CONTROL.value: 2,
    ActionType.REROUTE.value: 2,
    ActionType.REQUEST_SUPPORT.value: 1,
}


# --------------------------------------------------------------------------
# Scoring / arbitration helpers
# --------------------------------------------------------------------------
def action_priority(action: Action) -> int:
    return ACTION_PRIORITY.get(action.action, 0)


def severity(sim: Simulator, action: Action) -> float:
    """Worst-consequence proxy used as minimax tie-breaker."""
    nid = action.target or ""
    if nid in sim.nodes:
        node = sim.nodes[nid]
        return (
            sim.state.trapped.get(nid, 0)
            + 100.0 * sim.state.depth.get(nid, 0.0)
            + (50.0 if node.critical else 0.0)
            + node.pop / 100.0
        )
    if nid in sim.edges:
        e = sim.edges[nid]
        wet = sim.edge_wet(nid)
        return 100.0 * wet + (20.0 if e.underpass else 0.0)
    return 0.0


def action_score(sim: Simulator, action: Action) -> tuple[float, ...]:
    return (
        action_priority(action),
        severity(sim, action),
        -ROLE_RANK.get(action.agent, 9),
    )


def total_resources(actions: Iterable[Action], resources) -> dict[str, int]:
    used: dict[str, int] = {}
    for a in actions:
        for k, v in resource_requirements(a).items():
            used[k] = used.get(k, 0) + v
    return used


_OPPOSITE = {
    ("road_control", "close"): ("road_control", "open"),
    ("road_control", "open"): ("road_control", "close"),
    ("power_control", "cut"): ("power_control", "restore"),
    ("power_control", "restore"): ("power_control", "cut"),
}


def actions_contradict(a: Action, b: Action) -> bool:
    if a.target != b.target:
        return False
    return _OPPOSITE.get((a.action, a.mode or "")) == (b.action, b.mode or "")


def dup_free(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _graph_without_closures(sim: Simulator) -> nx.Graph:
    """Road network ignoring control closures (flooding still applies)."""
    g = nx.Graph()
    g.add_nodes_from(sim.nodes)
    for e in sim.scenario.edges:
        limit = UNDERPASS_DEPTH_LIMIT if e.underpass else ROAD_DEPTH_LIMIT
        wet = sim.edge_wet(e.id)
        if wet < limit:
            g.add_edge(e.source, e.target, weight=e.length, edge_id=e.id)
    return g


# --------------------------------------------------------------------------
# Conflict detection (spec §6.1)
# --------------------------------------------------------------------------
def detect_conflicts(
    scenario: Scenario,
    sim: Simulator,
    proposals: list[Action],
    observations: dict[str, dict] | None = None,
    round_no: int | None = None,
    max_reachability_checks: int = 12,
) -> list[Conflict]:
    rnd = round_no if round_no is not None else sim.state.round
    conflicts: list[Conflict] = []
    counter = 0

    def new_id() -> str:
        nonlocal counter
        counter += 1
        return f"c-{rnd}-{counter}"

    # 1. resource over-subscription
    by_resource: dict[str, list[Action]] = {}
    for a in proposals:
        for res in resource_requirements(a):
            by_resource.setdefault(res, []).append(a)
    for res, acts in by_resource.items():
        available = int(getattr(sim.state.resources, res))
        requested = sum(resource_requirements(a).get(res, 0) for a in acts)
        if requested > available:
            conflicts.append(
                Conflict(
                    conflict_id=new_id(),
                    round=rnd,
                    type=ConflictType.RESOURCE,
                    actions=list(acts),
                    description=f"{res}: requested {requested} > available {available}",
                )
            )

    # 2. contradictory actions on the same target
    for i in range(len(proposals)):
        for j in range(i + 1, len(proposals)):
            a, b = proposals[i], proposals[j]
            if actions_contradict(a, b):
                conflicts.append(
                    Conflict(
                        conflict_id=new_id(),
                        round=rnd,
                        type=ConflictType.CONTRADICTORY,
                        actions=[a, b],
                        description=f"{a.action}/{a.mode} vs {b.action}/{b.mode} on {a.target}",
                    )
                )

    # 3. reachability disrupted by closures (proposed now or already closed)
    proposed_closures = [
        a for a in proposals if a.action == ActionType.ROAD_CONTROL.value and a.mode == "close"
    ]
    closure_ids = [a.target for a in proposed_closures] + [
        eid for eid, closed in sim.state.road_closed.items() if closed
    ]
    closure_ids = [eid for eid in dup_free(closure_ids) if eid in sim.edges]
    dependents = [
        a
        for a in proposals
        if a.action in {ActionType.EVACUATE.value, ActionType.DISPATCH_RESCUE.value, ActionType.POWER_CONTROL.value}
        and a.mode != "cut"
        and a.target in sim.nodes
    ]
    if closure_ids and dependents:
        base_graph = _graph_without_closures(sim)
        closure_graph = base_graph.copy()
        for eid in closure_ids:
            e = sim.edges[eid]
            if closure_graph.has_edge(e.source, e.target):
                closure_graph.remove_edge(e.source, e.target)
        checked = 0
        for dep in dependents:
            if checked >= max_reachability_checks:
                break
            origin = DEPOT.get(dep.agent, "M")
            if origin not in base_graph or dep.target not in base_graph:
                continue
            if not nx.has_path(base_graph, origin, dep.target):
                continue
            checked += 1
            base_len = nx.shortest_path_length(base_graph, origin, dep.target, weight="weight")
            if dep.target in closure_graph and nx.has_path(closure_graph, origin, dep.target):
                new_len = nx.shortest_path_length(closure_graph, origin, dep.target, weight="weight")
                blocked = base_len > 0 and new_len > base_len * ROUTE_DISRUPTION_FACTOR
                reason = f"route {origin}->{dep.target} {base_len:.1f} -> {new_len:.1f} km"
            else:
                blocked = True
                reason = f"route {origin}->{dep.target} disconnected"
            if blocked:
                conflicts.append(
                    Conflict(
                        conflict_id=new_id(),
                        round=rnd,
                        type=ConflictType.REACHABILITY,
                        actions=proposed_closures + [dep],
                        description=(
                            f"closure(s) {','.join(closure_ids)} block {dep.action}@{dep.target}: {reason}"
                        ),
                    )
                )

    # 4. observation discrepancy (same field, gap over threshold)
    if observations and len(observations) >= 2:
        roles = list(observations)
        seen: set[tuple[str, str]] = set()
        for i in range(len(roles)):
            for j in range(i + 1, len(roles)):
                oi, oj = observations[roles[i]], observations[roles[j]]
                di = oi.get("depth", {})
                dj = oj.get("depth", {})
                for nid in di:
                    if nid not in dj:
                        continue
                    if abs(float(di[nid]) - float(dj[nid])) > OBS_DEPTH_THRESHOLD:
                        key = (roles[i], nid) if roles[i] < roles[j] else (roles[j], nid)
                        if key in seen:
                            continue
                        seen.add(key)
                        conflicts.append(
                            Conflict(
                                conflict_id=new_id(),
                                round=rnd,
                                type=ConflictType.OBSERVATION,
                                actions=[],
                                description=(
                                    f"depth@{nid}: {roles[i]}={di[nid]:.2f} vs "
                                    f"{roles[j]}={dj[nid]:.2f} (> {OBS_DEPTH_THRESHOLD})"
                                ),
                            )
                        )
    return conflicts


# --------------------------------------------------------------------------
# M1: first-come, role order tie-break (spec §6.2)
# --------------------------------------------------------------------------
def first_come(
    sim: Simulator,
    proposals: list[Action],
    arrival: list[int] | None = None,
    max_actions: int = MAX_ACTIONS_PER_ROUND,
) -> tuple[list[Action], list[dict]]:
    """Allocate shared resources in arrival order; ties by role priority."""
    idx = list(range(len(proposals)))
    if arrival is None:
        arrival = list(range(len(proposals)))
    order = sorted(
        idx,
        key=lambda i: (arrival[i], ROLE_RANK.get(proposals[i].agent, 9), i),
    )
    selected: list[Action] = []
    log: list[dict] = []
    for i in order:
        a = proposals[i]
        if len(selected) >= max_actions:
            log.append({"action": a.to_dict(), "status": "rejected", "reason": "action budget full"})
            continue
        res_err = ""
        for key, need in resource_requirements(a).items():
            have = int(getattr(sim.state.resources, key)) - sum(
                resource_requirements(s).get(key, 0) for s in selected
            )
            if need > have:
                res_err = f"{key} exhausted ({have} left)"
                break
        if res_err:
            log.append({"action": a.to_dict(), "status": "rejected", "reason": res_err})
            continue
        selected.append(a)
        log.append({"action": a.to_dict(), "status": "accepted", "reason": "first-come"})
    return selected, log


# --------------------------------------------------------------------------
# Coordinator (M2/M3/M4): only selects/merges existing proposals
# --------------------------------------------------------------------------
def coordinator_select(
    sim: Simulator,
    proposals: list[Action],
    conflicts: list[Conflict],
    context: str = "blackboard",
    chooser: Callable[[Simulator, list[Action], list[Conflict], str], list[Action]] | None = None,
    max_actions: int = MAX_ACTIONS_PER_ROUND,
) -> tuple[list[Action], dict]:
    """Pick <=4 proposals under the frozen priority and resource budget."""
    if chooser is not None:
        selected = chooser(sim, proposals, conflicts, context)
        requested_keys = [a.key() for a in selected]
        valid_selection = any(a.key() in {p.key() for p in proposals} for a in selected[:max_actions])
        selected = _sanitize_selection(sim, proposals, selected, max_actions)
    else:
        requested_keys = []
        valid_selection = False
        selected = _greedy_select(sim, proposals, max_actions)
    rejected = [a for a in proposals if a not in selected]
    return selected, {
        "selected": [a.to_dict() for a in selected],
        "rejected": [a.to_dict() for a in rejected],
        "conflicts_noted": [c.conflict_id for c in conflicts],
        "context": context,
        "fallback": chooser is not None and not valid_selection,
        "requested_keys": requested_keys,
    }


def _sanitize_selection(sim, proposals, selected, max_actions) -> list[Action]:
    allowed = {id(a) for a in proposals} | {a.key() for a in proposals}
    out: list[Action] = []
    for a in selected[:max_actions]:
        if id(a) in allowed or a.key() in allowed:
            out.append(a)
    return out or _greedy_select(sim, proposals, max_actions)


def _greedy_select(sim: Simulator, proposals: list[Action], max_actions: int) -> list[Action]:
    available = sim.state.resources.copy()
    chosen: list[Action] = []
    for a in sorted(proposals, key=lambda x: action_score(sim, x), reverse=True):
        if len(chosen) >= max_actions:
            break
        if any(actions_contradict(a, c) for c in chosen):
            continue
        needs = resource_requirements(a)
        if any(need > int(getattr(available, key)) for key, need in needs.items()):
            continue
        for key, need in needs.items():
            setattr(available, key, getattr(available, key) - need)
        chosen.append(a)
    return chosen


# --------------------------------------------------------------------------
# M3: structured negotiation, max two rounds
# --------------------------------------------------------------------------
def _structured_message(conflict: Conflict, agent: str, offer: str, request: str, rationale: str) -> dict:
    return {
        "conflict_id": conflict.conflict_id,
        "agent": agent,
        "offer": offer,
        "request": request,
        "rationale": rationale,
        "round": 1,
    }


def negotiate(
    sim: Simulator,
    proposals: list[Action],
    conflicts: list[Conflict],
    max_rounds: int = 2,
    responder: Callable[[Conflict, dict], str] | None = None,
) -> tuple[list[Action], list[dict], list[Conflict]]:
    """Deterministic structured bargaining between the two sides of a conflict.

    Round 1: higher-priority side offers a concrete compromise and states a
    request.  Round 2 (if needed): the other side accepts or rejects.  A
    rejected bargain falls through to the coordinator.
    """
    revised = [Action(**a.to_dict()) for a in proposals]
    messages: list[dict] = []
    for conflict in conflicts:
        if conflict.type == ConflictType.OBSERVATION:
            conflict.resolved = True
            conflict.resolution = "raw observations exchanged in negotiation"
            conflict.consensus_rounds = 1
            messages.append(
                _structured_message(conflict, "协调者", "share raw sensor reading", "reconcile depth", conflict.description)
            )
            continue
        acts = [a for a in conflict.actions if a in revised]
        if len(acts) < 2:
            conflict.resolution = "environment constraint; no bilateral bargaining"
            conflict.resolved = False
            continue
        acts_sorted = sorted(acts, key=lambda x: action_score(sim, x), reverse=True)
        lead, other = acts_sorted[0], acts_sorted[-1]
        conflict.consensus_rounds = 1
        msg = _structured_message(
            conflict,
            lead.agent,
            offer=_offer_for(conflict, lead),
            request=_request_for(conflict, lead, other),
            rationale=f"{lead.action}@{lead.target} is higher priority",
        )
        messages.append(msg)
        reply = responder(conflict, msg) if responder else "accept"
        messages.append(
            {
                "conflict_id": conflict.conflict_id,
                "agent": other.agent,
                "offer": "accept" if reply == "accept" else "reject",
                "request": "",
                "rationale": "accept compromise" if reply == "accept" else "reject; escalate to coordinator",
                "round": 2,
            }
        )
        if reply == "accept" and max_rounds >= 2:
            _apply_bargain(conflict, revised, lead, other)
            conflict.resolved = True
            conflict.resolution = f"negotiated: {lead.action}@{lead.target} prioritized"
            conflict.consensus_rounds = 1
        else:
            conflict.resolved = False
            conflict.resolution = "no agreement after 2 rounds; escalated"
            conflict.consensus_rounds = max_rounds
    return revised, messages, conflicts


def _offer_for(conflict: Conflict, lead: Action) -> str:
    if conflict.type == ConflictType.RESOURCE:
        return f"take {lead.amount} unit(s), other side shares remainder"
    if conflict.type == ConflictType.CONTRADICTORY:
        return f"keep {lead.mode} on {lead.target}"
    if conflict.type == ConflictType.REACHABILITY:
        return f"keep {lead.target} closed only until dependent convoy passes"
    return "share raw sensor reading"


def _request_for(conflict: Conflict, lead: Action, other: Action) -> str:
    if conflict.type == ConflictType.RESOURCE:
        return f"{other.agent} reduce or withdraw request for {other.action}@{other.target}"
    if conflict.type == ConflictType.CONTRADICTORY:
        return f"{other.agent} drop {other.mode} on {other.target}"
    if conflict.type == ConflictType.REACHABILITY:
        return f"{other.agent} accept escort / alternate route for {other.target}"
    return f"{other.agent} exchange observation"


def _apply_bargain(conflict: Conflict, revised: list[Action], lead: Action, other: Action) -> None:
    if conflict.type == ConflictType.RESOURCE:
        # keep the highest-priority requests that fit, withdraw the rest
        acts = sorted(
            [a for a in conflict.actions if a in revised],
            key=lambda x: action_priority(x),
            reverse=True,
        )
        budget = int(conflict.description.rsplit("available ", 1)[-1]) if "available " in conflict.description else 10**6
        used = 0
        for a in acts:
            need = max(resource_requirements(a).values(), default=0)
            if used + need > budget:
                revised.remove(a)
            else:
                used += need
    elif conflict.type == ConflictType.CONTRADICTORY:
        if other in revised:
            revised.remove(other)
    elif conflict.type == ConflictType.REACHABILITY:
        closures = [
            a for a in conflict.actions
            if a.action == ActionType.ROAD_CONTROL.value and a.mode == "close"
        ]
        deps = [
            a for a in conflict.actions
            if a.action in {ActionType.DISPATCH_RESCUE.value, ActionType.EVACUATE.value}
        ]
        if deps:
            # life safety wins: closure yields for the convoy
            for c in closures:
                if c in revised:
                    revised.remove(c)
        else:
            # repair/protection yields to the closure (escort / alternate route)
            if other in revised:
                revised.remove(other)


# --------------------------------------------------------------------------
# Rule baseline R (spec §5, design doc §7)
# --------------------------------------------------------------------------
def rule_policy(sim: Simulator, candidate_limit: int | None = MAX_ACTIONS_PER_ROUND) -> list[Action]:
    sc = sim.scenario
    st = sim.state
    cands: list[Action] = []

    def add(agent: str, action: str, target: str | None = None, mode: str | None = None, amount: int = 1):
        a = Action(agent=agent, action=action, target=target, mode=mode, amount=amount, rationale="rule baseline")
        if a.action in ROLE_ALLOWED.get(agent, set()) and validate_action(sc, st, a, sim.reachable).ok:
            cands.append(a)

    # alert / support
    if st.rain >= 30 and st.alert_level < 3:
        add("气象", "issue_alert", None, None, 1)
    districts = [n for n in sc.nodes if n.type == NodeType.DISTRICT]
    unmet = sum(st.trapped[n.id] for n in districts)
    total_pop = sum(n.pop for n in districts) or 1
    if unmet / total_pop > 0.30 and st.resources.support_requests > 0:
        add("应急", "request_support", None, None, 1)

    # risk ranking for pumps
    maxpop = max((n.pop for n in sc.nodes), default=1) or 1
    risks = []
    for n in sc.nodes:
        if n.type not in {NodeType.DISTRICT, NodeType.INTERSECTION}:
            continue
        risk = (
            0.4 * min(1.0, st.depth[n.id] / 1.0)
            + 0.3 * min(1.0, st.trapped[n.id] / 50.0)
            + 0.2 * (1.0 if n.critical else 0.0)
            + 0.1 * n.pop / maxpop
        )
        risks.append((risk, n.id))
    risks.sort(reverse=True)
    pump_targets = [nid for risk, nid in risks if st.depth[nid] > 0.05][:2]
    reserve = 1
    for nid in pump_targets:
        if st.resources.pumps - sum(1 for a in cands if a.action == "deploy_pump") <= reserve:
            break
        add("应急", "deploy_pump", nid, None, 1)

    # road closures / reroutes on flooded links
    for e in sc.edges:
        wet = sim.edge_wet(e.id)
        limit = UNDERPASS_DEPTH_LIMIT if e.underpass else ROAD_DEPTH_LIMIT
        if wet > limit and not st.road_closed.get(e.id, False):
            add("交通", "road_control", e.id, "close", 1)
        elif st.road_closed.get(e.id, False):
            add("交通", "reroute", e.id, None, 1)

    # shelter first if needed
    open_cap = sum(
        sim.nodes[nid].shelter_capacity - st.shelter_occupancy.get(nid, 0)
        for nid, status in st.shelter_status.items()
        if status.value == "open"
    )
    if open_cap < 100 and st.resources.shelters > 0 and st.resources.supplies >= 500:
        for nid, status in st.shelter_status.items():
            if status.value == "closed":
                add("应急", "open_shelter", nid, None, 1)
                break

    # evacuation when deep water or many trapped
    evac_targets = [nid for _, nid in risks if st.trapped[nid] > 0]
    for nid in evac_targets[:2]:
        if st.depth[nid] > 0.50 or st.trapped[nid] > 20:
            add("应急", "evacuate", nid, None, min(2, st.resources.rescue_teams))

    # rescue top trapped nodes
    for nid in evac_targets[:2]:
        add("应急", "dispatch_rescue", nid, None, 1)

    # power rules
    for sid, status in st.substation_status.items():
        if status.value == "tripped":
            add("能源", "power_control", sid, "restore", 1)
        elif st.depth.get(sid, 0.0) > SUBSTATION_TRIP_DEPTH and status.value == "on":
            add("能源", "power_control", sid, "cut", 1)
        elif st.depth.get(sid, 0.0) < 0.20 and status.value == "repairing":
            pass
    for hid, power in st.hospital_power.items():
        if power.value == "off":
            add("能源", "power_control", hid, "generator", 1)
        elif power.value in {"generator", "battery"} and all(
            v.value == "on" for v in st.substation_status.values()
        ):
            add("能源", "power_control", hid, "restore", 1)

    # support when unmet demand is large
    if unmet / total_pop > 0.30 and st.resources.support_requests > 0:
        add("应急", "request_support", None, None, 1)

    cands.sort(key=lambda a: action_score(sim, a), reverse=True)
    return cands if candidate_limit is None else cands[:candidate_limit]


__all__ = [
    "detect_conflicts",
    "first_come",
    "coordinator_select",
    "negotiate",
    "rule_policy",
    "action_score",
    "actions_contradict",
    "total_resources",
    "Role",
]
