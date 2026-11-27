"""Deterministic urban-flood simulator.

The environment is code, never an LLM (design principle 1).  One round is
15 simulated minutes.  Transition order follows spec §4.
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from .actions import (
    AMBULANCE_CAPACITY,
    EVAC_PER_TEAM,
    EXECUTION_ORDER,
    ORDER_INDEX,
    PUMP_DRAIN_PER_ROUND,
    PUMP_ROUNDS,
    SHELTER_CAPACITY_GAIN,
    SHELTER_SUPPLY_COST,
    SUPPORT_DELAY,
    resource_requirements,
)
from .types import (
    Action,
    ActionType,
    Condition,
    HospitalPower,
    NodeType,
    Scenario,
    ShelterStatus,
    State,
    SubstationStatus,
)

ROAD_DEPTH_LIMIT = 0.30
UNDERPASS_DEPTH_LIMIT = 0.50
SUBSTATION_TRIP_DEPTH = 0.40
MAX_DEPTH = 3.0
DEFAULT_GENERATOR_ROUNDS = 3
BATTERY_ROUNDS = 1
REPAIR_ROUNDS = 2
SUPPORT_GRANT = {"pumps": 1, "rescue_teams": 1, "supplies": 200}
DEPOT = {"气象": "J1", "交通": "J1", "能源": "A", "应急": "M"}

# Loss weights are frozen, spec §7.
LOSS_WEIGHTS = {
    "untreated_trapped": 0.40,
    "critical_outage": 0.25,
    "water_depth_time": 0.15,
    "road_closure": 0.10,
    "resource_waste": 0.10,
}


@dataclass
class ActionResult:
    action: Action
    ok: bool
    detail: str
    effect: dict

    def to_dict(self) -> dict:
        return {
            "action": self.action.to_dict(),
            "ok": self.ok,
            "detail": self.detail,
            "effect": self.effect,
        }


class Simulator:
    def __init__(self, scenario: Scenario, seed: int = 0):
        self.scenario = scenario
        self.seed = seed
        self.nodes = scenario.node_map()
        self.edges = scenario.edge_map()
        self.state = self.reset()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def reset(self) -> State:
        s = State(round=0, resources=self.scenario.resources.copy())
        for n in self.scenario.nodes:
            s.depth[n.id] = 0.0
            s.trapped[n.id] = 0
            s.evacuated[n.id] = 0
            s.per_node_loss[n.id] = 0.0
            if n.type == NodeType.SHELTER:
                s.shelter_status[n.id] = ShelterStatus.CLOSED
                s.shelter_occupancy[n.id] = 0
                s.shelter_preparing[n.id] = 0
            if n.type == NodeType.HOSPITAL:
                s.hospital_power[n.id] = HospitalPower.GRID
                s.generator_left[n.id] = DEFAULT_GENERATOR_ROUNDS
                s.battery_left[n.id] = 0
            if n.type == NodeType.SUBSTATION:
                s.substation_status[n.id] = SubstationStatus.ON
                s.substation_repair_left[n.id] = 0
            if n.type == NodeType.PUMP:
                s.pump_powered[n.id] = True
        self.trapped_generated = 0
        self.total_rounds = 0
        self._initial_resource_units = sum(
            v for k, v in s.resources.to_dict().items() if k != "supplies"
        ) + s.resources.supplies // 100
        self.state = s
        return s

    # ------------------------------------------------------------------
    # Geometry / reachability
    # ------------------------------------------------------------------
    def edge_wet(self, edge_id: str) -> float:
        """Surface water controlling a road link.

        Only district endpoints contribute; access roads next to hospitals,
        substations, pump stations and shelters are treated as protected
        (documented simplification).  Links between two non-district nodes use
        0.0 m.
        """
        e = self.edges[edge_id]
        depths = []
        for nid in (e.source, e.target):
            node = self.nodes[nid]
            if node.type == NodeType.DISTRICT:
                depths.append(self.state.depth.get(nid, 0.0))
        return max(depths) if depths else 0.0

    def road_passable(self) -> dict[str, bool]:
        out: dict[str, bool] = {}
        for e in self.scenario.edges:
            limit = UNDERPASS_DEPTH_LIMIT if e.underpass else ROAD_DEPTH_LIMIT
            wet = self.edge_wet(e.id)
            out[e.id] = (not self.state.road_closed.get(e.id, False)) and wet < limit
        return out

    def passable_edges(self) -> list[str]:
        flags = self.road_passable()
        return [eid for eid, ok in flags.items() if ok]

    def graph(self) -> nx.Graph:
        g = nx.Graph()
        g.add_nodes_from(self.nodes)
        for eid in self.passable_edges():
            e = self.edges[eid]
            g.add_edge(e.source, e.target, weight=e.length, edge_id=eid)
        return g

    def reachable(self, origin: str, target: str) -> bool:
        if origin not in self.nodes or target not in self.nodes:
            return False
        return nx.has_path(self.graph(), origin, target)

    def path_length(self, origin: str, target: str) -> float:
        g = self.graph()
        if origin not in g or target not in g or not nx.has_path(g, origin, target):
            return float("inf")
        return float(nx.shortest_path_length(g, origin, target, weight="weight"))

    # ------------------------------------------------------------------
    # Environment transition (spec §4 steps 1-6)
    # ------------------------------------------------------------------
    def begin_round(self, rnd: int) -> dict:
        self.state.round = rnd
        ev = self.scenario.event_for(rnd)
        self.state.rain = ev.rain
        info: dict = {"round": rnd, "rain": ev.rain, "notes": ev.notes, "events": []}

        # scripted shocks that happen before physics
        if ev.rain:
            info["events"].append(f"rain {ev.rain} mm/h")
        if ev.power:
            self._apply_power_event(ev.power, info)
        if ev.generator_rounds is not None:
            for nid in self.state.generator_left:
                self.state.generator_left[nid] = int(ev.generator_rounds)
        if ev.battery_rounds is not None:
            for nid in self.state.battery_left:
                self.state.battery_left[nid] = int(ev.battery_rounds)
        if ev.trip_substations:
            for sid in ev.trip_substations:
                if sid in self.state.substation_status:
                    self.state.substation_status[sid] = SubstationStatus.TRIPPED
                    self.state.substation_repair_left[sid] = 0
                    info["events"].append(f"{sid} tripped")
        if ev.close_edges:
            for eid in ev.close_edges:
                if eid in self.edges:
                    self.state.road_closed[eid] = True
                    info["events"].append(f"{eid} closed by script")
        if ev.open_shelter:
            for sid in ev.open_shelter:
                if sid in self.state.shelter_status:
                    self.state.shelter_status[sid] = ShelterStatus.OPEN

        # 1. rain, drainage, pumps
        pump_factor = self._network_pump_factor()
        pump_drain: dict[str, float] = {}
        for dep in self.state.pump_deployments:
            pump_drain[dep.target] = pump_drain.get(dep.target, 0.0) + PUMP_DRAIN_PER_ROUND
        for n in self.scenario.nodes:
            depth = self.state.depth.get(n.id, 0.0)
            depth += ev.rain * self.scenario.runoff / 100.0
            depth -= n.drainage * pump_factor
            depth -= pump_drain.get(n.id, 0.0)
            self.state.depth[n.id] = round(min(MAX_DEPTH, max(0.0, depth)), 4)
        for dep in list(self.state.pump_deployments):
            dep.rounds_left -= 1
            if dep.rounds_left <= 0:
                self.state.pump_deployments.remove(dep)

        # 2-5 facilities, 6 trapped proxy
        self._facility_transition(info)
        self._trapped_transition(ev, info)
        for sid in ev.trip_substations:
            self._trip_substation(sid, info)
        self.state.patients += int(ev.patients)
        return info

    def _apply_power_event(self, mapping: dict[str, str], info: dict) -> None:
        for nid, value in mapping.items():
            node = self.nodes.get(nid)
            if node is None:
                continue
            if node.type == NodeType.HOSPITAL:
                self.state.hospital_power[nid] = HospitalPower(value)
                if value == HospitalPower.GENERATOR.value:
                    self.state.generator_left[nid] = max(
                        1, self.state.generator_left.get(nid, DEFAULT_GENERATOR_ROUNDS)
                    )
                if value == HospitalPower.BATTERY.value:
                    self.state.battery_left[nid] = max(1, self.state.battery_left.get(nid, BATTERY_ROUNDS))
            elif node.type == NodeType.SUBSTATION:
                self.state.substation_status[nid] = SubstationStatus(value)
            elif node.type == NodeType.PUMP:
                self.state.pump_powered[nid] = value not in {"off", "false", "0"}
            info["events"].append(f"power {nid}={value}")

    def _network_pump_factor(self) -> float:
        pumps = [nid for nid, n in self.nodes.items() if n.type == NodeType.PUMP]
        if pumps and any(not self.state.pump_powered.get(nid, True) for nid in pumps):
            return 0.5
        return 1.0

    def _trip_substation(self, sid: str, info: dict) -> None:
        self.state.substation_status[sid] = SubstationStatus.TRIPPED
        self.state.substation_repair_left[sid] = 0
        for nid, n in self.nodes.items():
            if n.type == NodeType.HOSPITAL and self.state.hospital_power[nid] == HospitalPower.GRID:
                self.state.hospital_power[nid] = HospitalPower.GENERATOR
                self.state.generator_left[nid] = max(1, self.state.generator_left.get(nid, DEFAULT_GENERATOR_ROUNDS))
                info["events"].append(f"{sid} trip -> {nid} on generator")

    def _facility_transition(self, info: dict) -> None:
        for nid, n in self.nodes.items():
            depth = self.state.depth[nid]
            if n.type == NodeType.SUBSTATION:
                status = self.state.substation_status[nid]
                if status == SubstationStatus.ON and depth > SUBSTATION_TRIP_DEPTH:
                    self._trip_substation(nid, info)
                elif status == SubstationStatus.REPAIRING:
                    left = self.state.substation_repair_left[nid] - 1
                    self.state.substation_repair_left[nid] = max(0, left)
                    if left <= 0:
                        self.state.substation_status[nid] = SubstationStatus.ON
                        info["events"].append(f"{nid} repaired")
            elif n.type == NodeType.HOSPITAL:
                self._hospital_transition(nid, info)
            elif n.type == NodeType.PUMP:
                ss_ok = all(st == SubstationStatus.ON for st in self.state.substation_status.values())
                if not ss_ok and self.state.pump_powered.get(nid, True):
                    self.state.pump_powered[nid] = False
                    info["events"].append(f"{nid} lost power")
            elif n.type == NodeType.SHELTER:
                if self.state.shelter_status[nid] == ShelterStatus.PREPARING:
                    left = self.state.shelter_preparing[nid] - 1
                    self.state.shelter_preparing[nid] = max(0, left)
                    if left <= 0:
                        self.state.shelter_status[nid] = ShelterStatus.OPEN
                        info["events"].append(f"{nid} open")

        # support arrivals
        due = [r for r in self.state.support_arrivals if r <= self.state.round]
        for _ in due:
            self.state.support_arrivals.remove(_)
            self.state.resources.pumps += SUPPORT_GRANT["pumps"]
            self.state.resources.rescue_teams += SUPPORT_GRANT["rescue_teams"]
            self.state.resources.supplies += SUPPORT_GRANT["supplies"]
            info["events"].append("support arrived (+1 pump, +1 team, +200 supplies)")

    def _hospital_transition(self, nid: str, info: dict) -> None:
        power = self.state.hospital_power[nid]
        ss_ok = all(st == SubstationStatus.ON for st in self.state.substation_status.values())
        if power == HospitalPower.GRID and not ss_ok:
            self.state.hospital_power[nid] = HospitalPower.GENERATOR
            self.state.generator_left[nid] = max(1, self.state.generator_left.get(nid, DEFAULT_GENERATOR_ROUNDS))
            info["events"].append(f"{nid} switched to generator")

    def _hospital_countdown(self) -> list[str]:
        """Consume one round of backup power per round in which it is used."""
        events: list[str] = []
        for nid, power in list(self.state.hospital_power.items()):
            if power == HospitalPower.GENERATOR:
                left = self.state.generator_left[nid] - 1
                self.state.generator_left[nid] = max(0, left)
                if left <= 0:
                    self.state.hospital_power[nid] = HospitalPower.BATTERY
                    self.state.battery_left[nid] = BATTERY_ROUNDS
                    events.append(f"{nid} generator exhausted -> battery")
            elif power == HospitalPower.BATTERY:
                left = self.state.battery_left[nid] - 1
                self.state.battery_left[nid] = max(0, left)
                if left <= 0:
                    self.state.hospital_power[nid] = HospitalPower.OFF
                    events.append(f"{nid} battery exhausted -> outage")
        return events

    def _trapped_transition(self, ev, info: dict) -> None:
        coop = max(0.5, 1.0 - 0.15 * self.state.alert_level)
        for n in self.scenario.nodes:
            if n.type != NodeType.DISTRICT:
                continue
            remaining = max(0, n.pop - self.state.evacuated[n.id] - self.state.trapped[n.id])
            depth = self.state.depth[n.id]
            created = int(round(remaining * min(1.0, depth / 1.0) * 0.1 * coop))
            created = min(created, remaining)
            self.state.trapped[n.id] += created
            self.trapped_generated += created
        for nid, count in ev.trapped_new.items():
            self.state.trapped[nid] = self.state.trapped.get(nid, 0) + count
            self.trapped_generated += count
            info["events"].append(f"{nid} +{count} trapped (script)")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def execute_actions(self, actions: list[Action]) -> list[ActionResult]:
        ordered = sorted(
            enumerate(actions), key=lambda p: (ORDER_INDEX.get(p[1].action, 99), p[0])
        )
        results = [self.execute_action(a) for _, a in ordered]
        return results

    def execute_action(self, action: Action) -> ActionResult:
        at = action.action
        if at == ActionType.ISSUE_ALERT.value:
            effect = self._exec_alert(action)
        elif at == ActionType.REQUEST_SUPPORT.value:
            effect = self._exec_support(action)
        elif at == ActionType.POWER_CONTROL.value:
            effect = self._exec_power(action)
        elif at == ActionType.DEPLOY_PUMP.value:
            effect = self._exec_pump(action)
        elif at == ActionType.ROAD_CONTROL.value:
            effect = self._exec_road(action)
        elif at == ActionType.REROUTE.value:
            effect = self._exec_reroute(action)
        elif at == ActionType.DISPATCH_RESCUE.value:
            effect = self._exec_rescue(action)
        elif at == ActionType.EVACUATE.value:
            effect = self._exec_evacuate(action)
        elif at == ActionType.OPEN_SHELTER.value:
            effect = self._exec_shelter(action)
        else:
            return ActionResult(action, False, "unknown action", {})
        ok = not effect.get("error")
        if ok:
            for key, need in resource_requirements(action).items():
                setattr(self.state.resources, key, max(0, getattr(self.state.resources, key) - need))
        else:
            self.state.resource_waste += max(1, sum(resource_requirements(action).values()))
        return ActionResult(action, ok, effect.get("error", "ok"), effect)

    def _exec_alert(self, a: Action) -> dict:
        before = self.state.alert_level
        self.state.alert_level = min(3, self.state.alert_level + max(1, a.amount))
        return {"alert_level": self.state.alert_level, "previous": before}

    def _exec_support(self, a: Action) -> dict:
        if self.state.resources.support_requests <= 0:
            return {"error": "no support quota"}
        self.state.support_arrivals.append(self.state.round + SUPPORT_DELAY)
        return {"arrives_round": self.state.round + SUPPORT_DELAY}

    def _exec_power(self, a: Action) -> dict:
        nid = a.target or ""
        node = self.nodes.get(nid)
        if node is None:
            return {"error": "unknown node"}
        if a.mode == "generator":
            if node.type != NodeType.HOSPITAL:
                return {"error": "generator only for hospital"}
            self.state.hospital_power[nid] = HospitalPower.GENERATOR
            self.state.generator_left[nid] = max(
                self.state.generator_left.get(nid, 0), DEFAULT_GENERATOR_ROUNDS
            )
            return {"hospital_power": "generator", "left": self.state.generator_left[nid]}
        if a.mode == "cut":
            if node.type == NodeType.SUBSTATION:
                self.state.substation_status[nid] = SubstationStatus.TRIPPED
                return {"substation": "tripped"}
            if node.type == NodeType.HOSPITAL:
                self.state.hospital_power[nid] = HospitalPower.OFF
                return {"hospital_power": "off"}
            if node.type == NodeType.PUMP:
                self.state.pump_powered[nid] = False
                return {"pump_powered": False}
            return {"error": "cut not applicable"}
        if a.mode == "restore":
            if node.type == NodeType.SUBSTATION:
                if self.state.substation_status[nid] == SubstationStatus.TRIPPED:
                    self.state.substation_status[nid] = SubstationStatus.REPAIRING
                    self.state.substation_repair_left[nid] = REPAIR_ROUNDS
                    return {"substation": "repairing", "rounds": REPAIR_ROUNDS}
                return {"error": "substation not tripped"}
            if node.type == NodeType.HOSPITAL:
                if all(st == SubstationStatus.ON for st in self.state.substation_status.values()):
                    self.state.hospital_power[nid] = HospitalPower.GRID
                    return {"hospital_power": "grid"}
                return {"error": "grid unavailable (substation down)"}
            if node.type == NodeType.PUMP:
                if all(st == SubstationStatus.ON for st in self.state.substation_status.values()):
                    self.state.pump_powered[nid] = True
                    return {"pump_powered": True}
                return {"error": "grid unavailable (substation down)"}
        return {"error": f"unknown power mode {a.mode}"}

    def _exec_pump(self, a: Action) -> dict:
        nid = a.target or ""
        if nid not in self.nodes:
            return {"error": "unknown node"}
        count = max(1, a.amount)
        if self.state.resources.pumps < count:
            return {"error": "not enough pumps"}
        for _ in range(count):
            self.state.pump_deployments.append(self._new_pump(nid))
        return {"target": nid, "pumps": count, "rounds": PUMP_ROUNDS}

    def _new_pump(self, nid: str):
        from .types import PumpDeployment

        return PumpDeployment(target=nid, rounds_left=PUMP_ROUNDS)

    def _exec_road(self, a: Action) -> dict:
        eid = a.target or ""
        if eid not in self.edges:
            return {"error": "unknown edge"}
        if a.mode == "close":
            if self.state.resources.traffic_units < max(1, a.amount):
                return {"error": "not enough traffic units"}
            self.state.road_closed[eid] = True
            return {"edge": eid, "closed": True}
        if a.mode == "open":
            self.state.road_closed[eid] = False
            wet = max(
                self.state.depth.get(self.edges[eid].source, 0.0),
                self.state.depth.get(self.edges[eid].target, 0.0),
            )
            limit = UNDERPASS_DEPTH_LIMIT if self.edges[eid].underpass else ROAD_DEPTH_LIMIT
            return {"edge": eid, "closed": False, "passable": wet < limit, "wet": wet}
        return {"error": "unknown mode"}

    def _exec_reroute(self, a: Action) -> dict:
        eid = a.target or ""
        if eid not in self.edges:
            return {"error": "unknown edge"}
        return {"edge": eid, "rerouted": True, "extra_time_min": 8}

    def _exec_rescue(self, a: Action) -> dict:
        nid = a.target or ""
        node = self.nodes.get(nid)
        if node is None:
            return {"error": "unknown node"}
        if a.mode == "ambulance":
            count = max(1, a.amount)
            if self.state.resources.ambulances < count:
                return {"error": "not enough ambulances"}
            capacity = count * AMBULANCE_CAPACITY
        else:
            count = max(1, a.amount)
            if self.state.resources.rescue_teams < count:
                return {"error": "not enough rescue teams"}
            capacity = count * EVAC_PER_TEAM
        available = self.state.trapped.get(nid, 0)
        moved = min(capacity, available)
        self.state.trapped[nid] = available - moved
        self.state.evacuated[nid] = self.state.evacuated.get(nid, 0) + moved
        effect = {"rescued": moved, "mode": a.mode or "team"}
        if a.mode == "ambulance":
            h_off = any(p == HospitalPower.OFF for p in self.state.hospital_power.values())
            if h_off:
                self.state.casualties += moved
                effect["casualties"] = moved
            else:
                self.state.patients += moved
                effect["patients"] = moved
        return effect

    def _exec_evacuate(self, a: Action) -> dict:
        nid = a.target or ""
        if nid not in self.nodes:
            return {"error": "unknown node"}
        teams = max(1, a.amount)
        if self.state.resources.rescue_teams < teams:
            return {"error": "not enough rescue teams"}
        capacity = teams * EVAC_PER_TEAM
        available = self.state.trapped.get(nid, 0)
        moved = min(capacity, available)
        free = self._free_shelter_capacity()
        if free <= 0:
            return {"error": "no open shelter capacity"}
        moved = min(moved, free)
        if moved <= 0:
            return {"error": "no trapped population"}
        self.state.trapped[nid] = available - moved
        self.state.evacuated[nid] = self.state.evacuated.get(nid, 0) + moved
        self._assign_shelter(moved)
        return {"evacuated": moved, "shelter_free": free - moved}

    def _free_shelter_capacity(self) -> int:
        total = 0
        for sid, status in self.state.shelter_status.items():
            if status == ShelterStatus.OPEN:
                total += self.nodes[sid].shelter_capacity - self.state.shelter_occupancy.get(sid, 0)
        return total

    def _assign_shelter(self, people: int) -> None:
        left = people
        for sid in self.state.shelter_status:
            if left <= 0:
                break
            if self.state.shelter_status[sid] == ShelterStatus.OPEN:
                cap = self.nodes[sid].shelter_capacity
                room = cap - self.state.shelter_occupancy.get(sid, 0)
                take = min(room, left)
                self.state.shelter_occupancy[sid] = self.state.shelter_occupancy.get(sid, 0) + take
                left -= take

    def _exec_shelter(self, a: Action) -> dict:
        nid = a.target or ""
        node = self.nodes.get(nid)
        if node is None or node.type != NodeType.SHELTER:
            return {"error": "not a shelter"}
        if self.state.shelter_status.get(nid) != ShelterStatus.CLOSED:
            return {"error": "shelter not closed"}
        if self.state.resources.shelters <= 0 or self.state.resources.supplies < SHELTER_SUPPLY_COST:
            return {"error": "not enough shelter supplies"}
        self.state.shelter_status[nid] = ShelterStatus.PREPARING
        self.state.shelter_preparing[nid] = 1
        return {"shelter": nid, "opens_next_round": True, "capacity": SHELTER_CAPACITY_GAIN}

    # ------------------------------------------------------------------
    # Bookkeeping / metrics
    # ------------------------------------------------------------------
    def end_round(self) -> dict:
        s = self.state
        s.round = s.round
        self.total_rounds += 1
        hospital_events = self._hospital_countdown()
        for nid, power in s.hospital_power.items():
            if power == HospitalPower.OFF:
                s.casualties += int(round(s.patients * 0.1))
        crit_total = 0
        crit_down = 0
        for n in self.scenario.nodes:
            if not n.critical:
                continue
            crit_total += 1
            if n.type == NodeType.HOSPITAL and s.hospital_power[n.id] != HospitalPower.GRID:
                crit_down += 1
            elif n.type == NodeType.SUBSTATION and s.substation_status[n.id] != SubstationStatus.ON:
                crit_down += 1
            elif n.type == NodeType.PUMP and not s.pump_powered.get(n.id, True):
                crit_down += 1
        s.critical_outage_rounds += crit_down
        districts = [n for n in self.scenario.nodes if n.type == NodeType.DISTRICT]
        round_depth = sum(s.depth[n.id] for n in districts) / max(1, len(districts))
        s.depth_time_sum += round_depth
        flags = self.road_passable()
        s.road_closure_rounds += sum(1 for ok in flags.values() if not ok)
        untreated = sum(s.trapped.values())
        s.untreated_trapped_total += untreated
        for n in districts:
            s.per_node_loss[n.id] = s.per_node_loss.get(n.id, 0.0) + s.depth[n.id] + s.trapped[n.id] / 100.0
        return {
            "critical_down": crit_down,
            "critical_total": crit_total,
            "round_depth_mean": round(round_depth, 4),
            "closed_or_flooded_edges": sum(1 for ok in flags.values() if not ok),
            "untreated_trapped": untreated,
            "resources": s.resources.to_dict(),
            "hospital_events": hospital_events,
        }

    def metrics(self) -> dict:
        s = self.state
        rounds = max(1, self.total_rounds)
        crit_total = sum(1 for n in self.scenario.nodes if n.critical)
        districts = [n for n in self.scenario.nodes if n.type == NodeType.DISTRICT]
        final_trapped = sum(s.trapped.values())
        moved = sum(s.evacuated.values())
        untreated = final_trapped / max(1, final_trapped + moved)
        critical = s.critical_outage_rounds / max(1, crit_total * rounds)
        depth_metric = (s.depth_time_sum / rounds) / 1.0
        road = s.road_closure_rounds / max(1, len(self.scenario.edges) * rounds)
        waste = s.resource_waste / max(1, self._initial_resource_units)
        components = {
            "untreated_trapped": min(1.0, untreated),
            "critical_outage": min(1.0, critical),
            "water_depth_time": min(1.0, depth_metric),
            "road_closure": min(1.0, road),
            "resource_waste": min(1.0, waste),
        }
        loss = sum(LOSS_WEIGHTS[k] * v for k, v in components.items())
        losses = [s.per_node_loss.get(n.id, 0.0) for n in districts] or [0.0]
        return {
            "loss": round(loss, 6),
            "loss_components": {k: round(v, 6) for k, v in components.items()},
            "untreated_trapped": round(untreated, 6),
            "critical_outage": round(critical, 6),
            "water_depth_time": round(depth_metric, 6),
            "road_closure": round(road, 6),
            "resource_waste": round(waste, 6),
            "worst_district_loss": round(max(losses), 6),
            "gini": round(gini(losses), 6),
            "casualties": s.casualties,
            "raw": {
                "final_trapped": final_trapped,
                "evacuated": moved,
                "critical_outage_rounds": s.critical_outage_rounds,
                "critical_total": crit_total,
                "depth_time_sum": round(s.depth_time_sum, 6),
                "road_closure_rounds": s.road_closure_rounds,
                "resource_waste": s.resource_waste,
                "initial_resource_units": self._initial_resource_units,
                "rounds": self.total_rounds,
            },
        }

    def snapshot(self) -> dict:
        s = self.state
        return {
            "round": s.round,
            "rain": s.rain,
            "depth": {k: round(v, 4) for k, v in s.depth.items()},
            "road_passable": self.road_passable(),
            "road_closed": {k: v for k, v in s.road_closed.items() if v},
            "hospital_power": {k: v.value for k, v in s.hospital_power.items()},
            "substation_status": {k: v.value for k, v in s.substation_status.items()},
            "pump_powered": dict(s.pump_powered),
            "shelter_status": {k: v.value for k, v in s.shelter_status.items()},
            "shelter_occupancy": dict(s.shelter_occupancy),
            "resources": s.resources.to_dict(),
            "trapped": dict(s.trapped),
            "evacuated": dict(s.evacuated),
            "patients": s.patients,
            "alert_level": s.alert_level,
            "support_arrivals": list(s.support_arrivals),
            "casualties": s.casualties,
            "accumulators": {
                "critical_outage_rounds": s.critical_outage_rounds,
                "depth_time_sum": round(s.depth_time_sum, 6),
                "road_closure_rounds": s.road_closure_rounds,
                "resource_waste": s.resource_waste,
                "untreated_trapped_total": s.untreated_trapped_total,
            },
        }


def gini(values: list[float]) -> float:
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        return 0.0
    total = sum(vals)
    if total <= 0:
        return 0.0
    cumulative = 0.0
    for i, v in enumerate(vals, start=1):
        cumulative += i * v
    return round((2 * cumulative) / (n * total) - (n + 1) / n, 6)


__all__ = [
    "Simulator",
    "ActionResult",
    "DEPOT",
    "LOSS_WEIGHTS",
    "ROAD_DEPTH_LIMIT",
    "UNDERPASS_DEPTH_LIMIT",
    "SUBSTATION_TRIP_DEPTH",
    "Condition",
]