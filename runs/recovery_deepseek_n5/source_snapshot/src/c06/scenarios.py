"""Scenario loading and validation (contract: C06/spec.md §3.1)."""
from __future__ import annotations

import json
from pathlib import Path

from .types import (
    REQUIRED_NODE_TYPES,
    DesignedConflict,
    Edge,
    Event,
    Node,
    Resources,
    Scenario,
)

SCENARIO_IDS = ("S1", "S2", "S3")

NODE_FIELDS = ("id", "name", "type", "pop", "critical", "drainage", "shelter_capacity")
EDGE_FIELDS = ("id", "from", "to", "length", "underpass")
RESOURCE_FIELDS = (
    "pumps",
    "rescue_teams",
    "ambulances",
    "traffic_units",
    "repair_crews",
    "shelters",
    "supplies",
    "support_requests",
)


class ScenarioError(ValueError):
    """Raised when a scenario file violates the data contract."""


def default_dir() -> Path:
    """Locate ``C06/scenarios`` without depending on the working directory."""
    here = Path(__file__).resolve()
    for cand in (Path.cwd() / "scenarios", here.parents[2] / "scenarios"):
        if (cand / "s1.json").exists():
            return cand
    return here.parents[2] / "scenarios"


def scenario_path(name_or_path: str | Path) -> Path:
    p = Path(name_or_path)
    if p.exists():
        return p
    stem = str(name_or_path).lower()
    if not stem.endswith(".json"):
        stem += ".json"
    return default_dir() / stem


def _require(d: dict, fields: tuple[str, ...], where: str) -> None:
    missing = [f for f in fields if f not in d]
    if missing:
        raise ScenarioError(f"{where}: missing fields {missing}")


def validate_scenario(sc: Scenario) -> Scenario:
    if sc.id not in SCENARIO_IDS:
        raise ScenarioError(f"unknown scenario id {sc.id!r}")
    if sc.rounds != 5:
        raise ScenarioError(f"{sc.id}: rounds must be 5, got {sc.rounds}")
    if len(sc.nodes) < 12:
        raise ScenarioError(f"{sc.id}: need >= 12 nodes, got {len(sc.nodes)}")
    if not (20 <= len(sc.edges) <= 25):
        raise ScenarioError(f"{sc.id}: need 20-25 edges, got {len(sc.edges)}")
    ids = [n.id for n in sc.nodes]
    if len(ids) != len(set(ids)):
        raise ScenarioError(f"{sc.id}: duplicate node ids")
    types = {n.type for n in sc.nodes}
    if not REQUIRED_NODE_TYPES.issubset(types):
        raise ScenarioError(f"{sc.id}: missing node types {REQUIRED_NODE_TYPES - types}")
    edge_ids = [e.id for e in sc.edges]
    if len(edge_ids) != len(set(edge_ids)):
        raise ScenarioError(f"{sc.id}: duplicate edge ids")
    for e in sc.edges:
        if e.source not in ids or e.target not in ids:
            raise ScenarioError(f"{sc.id}: edge {e.id} references unknown node")
    for ev in sc.events:
        if not (1 <= ev.round <= sc.rounds):
            raise ScenarioError(f"{sc.id}: event round {ev.round} out of range")
    rounds_seen = {e.round for e in sc.events}
    if rounds_seen != set(range(1, sc.rounds + 1)):
        raise ScenarioError(f"{sc.id}: events must cover every round")
    if len(sc.designed_conflicts) < 2:
        raise ScenarioError(f"{sc.id}: need >= 2 designed conflicts")
    if any(c.round < 1 or c.round > sc.rounds for c in sc.designed_conflicts):
        raise ScenarioError(f"{sc.id}: designed conflict round out of range")
    return sc


def parse_scenario(data: dict) -> Scenario:
    _require(data, ("id", "name", "rounds", "nodes", "edges", "resources", "events"), "scenario")
    for i, nd in enumerate(data["nodes"]):
        _require(nd, NODE_FIELDS, f"nodes[{i}]")
    for i, ed in enumerate(data["edges"]):
        _require(ed, EDGE_FIELDS, f"edges[{i}]")
    _require(data["resources"], RESOURCE_FIELDS, "resources")
    for i, ev in enumerate(data["events"]):
        _require(ev, ("round", "rain"), f"events[{i}]")
    sc = Scenario(
        id=str(data["id"]),
        name=str(data["name"]),
        rounds=int(data["rounds"]),
        nodes=[Node.from_dict(n) for n in data["nodes"]],
        edges=[Edge.from_dict(e) for e in data["edges"]],
        resources=Resources.from_dict(data["resources"]),
        events=[Event.from_dict(e) for e in data["events"]],
        designed_conflicts=[DesignedConflict.from_dict(c) for c in data.get("designed_conflicts", [])],
        runoff=float(data.get("runoff", 0.8)),
    )
    return validate_scenario(sc)


def load_scenario(name_or_path: str | Path) -> Scenario:
    path = scenario_path(name_or_path)
    if not path.exists():
        raise ScenarioError(f"scenario file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return parse_scenario(data)


def load_all() -> dict[str, Scenario]:
    return {sid: load_scenario(sid) for sid in SCENARIO_IDS}