"""Core data types for the C06 urban-flood mechanism experiment.

Everything here is plain data; no I/O and no LLM calls.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# --------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------
class NodeType(str, Enum):
    DISTRICT = "district"
    INTERSECTION = "intersection"
    HOSPITAL = "hospital"
    SUBSTATION = "substation"
    PUMP = "pump"
    SHELTER = "shelter"


REQUIRED_NODE_TYPES = {
    NodeType.DISTRICT,
    NodeType.HOSPITAL,
    NodeType.SUBSTATION,
    NodeType.PUMP,
    NodeType.SHELTER,
}


class ActionType(str, Enum):
    DEPLOY_PUMP = "deploy_pump"
    ROAD_CONTROL = "road_control"
    REROUTE = "reroute"
    EVACUATE = "evacuate"
    OPEN_SHELTER = "open_shelter"
    DISPATCH_RESCUE = "dispatch_rescue"
    POWER_CONTROL = "power_control"
    REQUEST_SUPPORT = "request_support"
    ISSUE_ALERT = "issue_alert"


ALL_ACTIONS = [a.value for a in ActionType]


class Mode(str, Enum):
    """Optional mode strings used by parameterised actions."""

    CLOSE = "close"
    OPEN = "open"
    CUT = "cut"
    RESTORE = "restore"
    GENERATOR = "generator"


ALLOWED_MODES: dict[str, set[str]] = {
    ActionType.ROAD_CONTROL.value: {"close", "open"},
    ActionType.POWER_CONTROL.value: {"cut", "restore", "generator"},
}


class Role(str, Enum):
    METEOROLOGY = "气象"
    TRAFFIC = "交通"
    ENERGY = "能源"
    EMERGENCY = "应急"


# Order used for M1 tie-breaking: 应急 > 交通 > 能源 > 气象
ROLE_PRIORITY = [Role.EMERGENCY, Role.TRAFFIC, Role.ENERGY, Role.METEOROLOGY]
ALL_ROLES = [Role.METEOROLOGY, Role.TRAFFIC, Role.ENERGY, Role.EMERGENCY]


class Condition(str, Enum):
    R = "R"      # rule baseline
    S = "S"      # single LLM, full information
    M1 = "M1"    # four agents, local info, first-come
    M2 = "M2"    # four agents, shared blackboard, coordinator
    M3 = "M3"    # four agents, shared blackboard, negotiation + coordinator
    M4 = "M4"    # four agents, local info, coordinator (optional)


ALL_CONDITIONS = [c.value for c in Condition]


class ConflictType(str, Enum):
    RESOURCE = "resource"
    CONTRADICTORY = "contradictory"
    REACHABILITY = "reachability"
    OBSERVATION = "observation"


class HospitalPower(str, Enum):
    GRID = "grid"
    GENERATOR = "generator"
    BATTERY = "battery"
    OFF = "off"


class SubstationStatus(str, Enum):
    ON = "on"
    TRIPPED = "tripped"
    REPAIRING = "repairing"


class ShelterStatus(str, Enum):
    CLOSED = "closed"
    PREPARING = "preparing"
    OPEN = "open"


# --------------------------------------------------------------------------
# Static world description (loaded from scenario JSON)
# --------------------------------------------------------------------------
@dataclass
class Node:
    id: str
    name: str
    type: NodeType
    pop: int = 0
    critical: bool = False
    drainage: float = 0.0
    shelter_capacity: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Node":
        return cls(
            id=str(d["id"]),
            name=str(d.get("name", d["id"])),
            type=NodeType(d["type"]),
            pop=int(d.get("pop", 0)),
            critical=bool(d.get("critical", False)),
            drainage=float(d.get("drainage", 0.0)),
            shelter_capacity=int(d.get("shelter_capacity", 0)),
        )


@dataclass
class Edge:
    id: str
    source: str
    target: str
    length: float = 1.0
    underpass: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Edge":
        return cls(
            id=str(d["id"]),
            source=str(d["from"]),
            target=str(d["to"]),
            length=float(d.get("length", 1.0)),
            underpass=bool(d.get("underpass", False)),
        )

    @property
    def endpoints(self) -> tuple[str, str]:
        return (self.source, self.target)


@dataclass
class Resources:
    pumps: int = 3
    rescue_teams: int = 4
    ambulances: int = 2
    traffic_units: int = 3
    repair_crews: int = 2
    shelters: int = 2
    supplies: int = 1000
    support_requests: int = 2

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Resources":
        base = cls()
        for f in base.__dataclass_fields__:
            if f in d:
                setattr(base, f, int(d[f]))
        return base

    def to_dict(self) -> dict[str, int]:
        return {f: int(getattr(self, f)) for f in self.__dataclass_fields__}

    def copy(self) -> "Resources":
        return Resources(**self.to_dict())


@dataclass
class Event:
    """Scripted per-round environment event.

    ``rain`` is the design-doc value in mm/h units used by the toy model.
    Optional fields let scenarios force the designed shocks.
    """

    round: int
    rain: float
    notes: str = ""
    trapped_new: dict[str, int] = field(default_factory=dict)
    trip_substations: list[str] = field(default_factory=list)
    power: dict[str, str] = field(default_factory=dict)
    generator_rounds: int | None = None
    battery_rounds: int | None = None
    open_shelter: list[str] = field(default_factory=list)
    close_edges: list[str] = field(default_factory=list)
    pop: dict[str, int] = field(default_factory=dict)
    patients: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Event":
        return cls(
            round=int(d["round"]),
            rain=float(d.get("rain", 0.0)),
            notes=str(d.get("notes", "")),
            trapped_new={k: int(v) for k, v in d.get("trapped_new", {}).items()},
            trip_substations=list(d.get("trip_substations", [])),
            power={k: str(v) for k, v in d.get("power", {}).items()},
            generator_rounds=d.get("generator_rounds"),
            battery_rounds=d.get("battery_rounds"),
            open_shelter=list(d.get("open_shelter", [])),
            close_edges=list(d.get("close_edges", [])),
            pop={k: int(v) for k, v in d.get("pop", {}).items()},
            patients=int(d.get("patients", 0)),
        )


@dataclass
class DesignedConflict:
    round: int
    type: str
    agents: list[str]
    description: str

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DesignedConflict":
        return cls(
            round=int(d["round"]),
            type=str(d.get("type", "")),
            agents=[str(a) for a in d.get("agents", [])],
            description=str(d.get("description", "")),
        )


@dataclass
class Scenario:
    id: str
    name: str
    rounds: int
    nodes: list[Node]
    edges: list[Edge]
    resources: Resources
    events: list[Event]
    designed_conflicts: list[DesignedConflict] = field(default_factory=list)
    runoff: float = 0.8

    def node_map(self) -> dict[str, Node]:
        return {n.id: n for n in self.nodes}

    def edge_map(self) -> dict[str, Edge]:
        return {e.id: e for e in self.edges}

    def event_for(self, rnd: int) -> Event:
        for e in self.events:
            if e.round == rnd:
                return e
        return Event(round=rnd, rain=0.0, notes="no scripted event")


# --------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------
@dataclass
class Action:
    agent: str
    action: str
    target: str | None = None
    mode: str | None = None
    amount: int = 1
    rationale: str = ""
    expected_effect: str = ""
    proposal_id: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Action":
        return cls(
            agent=str(d.get("agent", "")),
            action=str(d.get("action", "")),
            target=d.get("target"),
            mode=d.get("mode"),
            amount=int(d.get("amount", 1)),
            rationale=str(d.get("rationale", "")),
            expected_effect=str(d.get("expected_effect", "")),
            proposal_id=str(d.get("proposal_id", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "action": self.action,
            "target": self.target,
            "mode": self.mode,
            "amount": self.amount,
            "rationale": self.rationale,
            "expected_effect": self.expected_effect,
            "proposal_id": self.proposal_id,
        }

    def key(self) -> str:
        return f"{self.agent}:{self.action}:{self.target}:{self.mode}:{self.amount}"


@dataclass
class ValidationResult:
    ok: bool
    reason: str = ""
    action: Action | None = None


@dataclass
class Conflict:
    conflict_id: str
    round: int
    type: ConflictType
    actions: list[Action]
    description: str
    resolved: bool = False
    resolution: str = ""
    consensus_rounds: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "round": self.round,
            "type": self.type.value,
            "actions": [a.to_dict() for a in self.actions],
            "description": self.description,
            "resolved": self.resolved,
            "resolution": self.resolution,
            "consensus_rounds": self.consensus_rounds,
        }


# --------------------------------------------------------------------------
# Dynamic state
# --------------------------------------------------------------------------
@dataclass
class PumpDeployment:
    target: str
    rounds_left: int


@dataclass
class State:
    round: int
    rain: float = 0.0
    depth: dict[str, float] = field(default_factory=dict)
    road_closed: dict[str, bool] = field(default_factory=dict)
    hospital_power: dict[str, HospitalPower] = field(default_factory=dict)
    generator_left: dict[str, int] = field(default_factory=dict)
    battery_left: dict[str, int] = field(default_factory=dict)
    substation_status: dict[str, SubstationStatus] = field(default_factory=dict)
    substation_repair_left: dict[str, int] = field(default_factory=dict)
    pump_powered: dict[str, bool] = field(default_factory=dict)
    shelter_status: dict[str, ShelterStatus] = field(default_factory=dict)
    shelter_occupancy: dict[str, int] = field(default_factory=dict)
    shelter_preparing: dict[str, int] = field(default_factory=dict)
    resources: Resources = field(default_factory=Resources)
    trapped: dict[str, int] = field(default_factory=dict)
    evacuated: dict[str, int] = field(default_factory=dict)
    patients: int = 0
    pump_deployments: list[PumpDeployment] = field(default_factory=list)
    support_arrivals: list[int] = field(default_factory=list)
    alert_level: int = 0
    # accumulators
    untreated_trapped_total: int = 0
    critical_outage_rounds: int = 0
    depth_time_sum: float = 0.0
    road_closure_rounds: int = 0
    resource_waste: int = 0
    casualties: int = 0
    per_node_loss: dict[str, float] = field(default_factory=dict)

    def copy(self) -> "State":
        import copy as _copy

        return _copy.deepcopy(self)