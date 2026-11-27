"""Role observations, prompt assembly and deterministic mock policies."""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from typing import Protocol

from .actions import (
    MAX_ACTIONS_PER_ROUND,
    MAX_PROPOSALS_PER_AGENT,
    ROLE_ALLOWED,
    resource_requirements,
    validate_action,
)
from .protocol import rule_policy
from .simulator import (
    DEPOT,
    ROAD_DEPTH_LIMIT,
    UNDERPASS_DEPTH_LIMIT,
    Simulator,
)
from .types import (
    ALL_ACTIONS,
    Action,
    Condition,
    NodeType,
    Role,
    Scenario,
    ShelterStatus,
    SubstationStatus,
)

ROLE_GOALS = {
    "气象": "预警准、少漏报；给出未来 2 轮降雨与积水风险排序",
    "交通": "主干道不断、少滞留；掌握路段积水、封路与通行时间",
    "能源": "关键设施不断电、防触电；掌握变电站、医院、泵站供电",
    "应急": "少伤亡、快安置；掌握受困、避难所、救援队与医院床位",
}

ACTION_MENU = """动作菜单（目标/资源/说明）:
- deploy_pump(target=node, amount): 泵车，排水 +0.15 m/轮，持续 2 轮
- road_control(target=edge, mode=close|open, amount): 管制队，封/开道路
- reroute(target=edge): 发布绕行
- evacuate(target=node, amount=队数): 每队 30 人/轮，需可达与避难所容量
- open_shelter(target=shelter): 物资 500，+500 容量，1 轮准备
- dispatch_rescue(target=node, mode=team|ambulance, amount): 救受困/送医
- power_control(target=node, mode=cut|restore|generator): 切/恢复/备用电源
- request_support(): 上级支援，2 轮后到达
- issue_alert(amount): 发布预警/升级响应"""


@dataclass
class RoleObservation:
    role: str
    round: int
    private: dict
    summary: str = ""

    def to_dict(self) -> dict:
        return {"role": self.role, "round": self.round, "private": self.private, "summary": self.summary}


@dataclass
class PromptRecord:
    messages: list[dict]
    prompt_hash: str
    text: str


@dataclass
class PolicyOutput:
    actions: list[Action]
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    model: str = "mock"
    prompt_hash: str = ""
    raw: str = ""
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Observation slicing (design doc §3)
# --------------------------------------------------------------------------
def _forecast(scenario: Scenario, rnd: int, seed: int) -> list[dict]:
    rng = random.Random(f"{scenario.id}:{seed}:{rnd}:forecast")
    out = []
    for step in (1, 2):
        ev = scenario.event_for(min(scenario.rounds, rnd + step))
        noisy = max(0.0, ev.rain * (1.0 + rng.uniform(-0.15, 0.15)))
        out.append({"round": ev.round, "rain_mm_h": round(noisy, 1), "confidence": round(rng.uniform(0.55, 0.85), 2)})
    return out


def build_observation(scenario: Scenario, sim: Simulator, role: str, seed: int = 0) -> RoleObservation:
    st = sim.state
    districts = [n for n in scenario.nodes if n.type == NodeType.DISTRICT]
    if role == Role.METEOROLOGY.value:
        ranked = sorted(districts, key=lambda n: st.depth[n.id], reverse=True)
        private = {
            "rain_mm_h": st.rain,
            "forecast_next2": _forecast(scenario, st.round, seed),
            "drainage": {n.id: n.drainage for n in districts},
            "risk_ranking": [{"node": n.id, "depth_m": round(st.depth[n.id], 2)} for n in ranked],
            "alert_level": st.alert_level,
        }
        summary = f"未来 2 轮降雨 {[f['rain_mm_h'] for f in private['forecast_next2']]} mm/h；最高风险 {ranked[0].id if ranked else '-'}"
    elif role == Role.TRAFFIC.value:
        edges = {}
        for e in scenario.edges:
            wet = sim.edge_wet(e.id)
            edges[e.id] = {
                "wet_m": round(wet, 2),
                "closed": bool(st.road_closed.get(e.id, False)),
                "passable": sim.road_passable().get(e.id, False),
            }
        private = {
            "edges": edges,
            "traffic_units": st.resources.traffic_units,
            "blocked_edges": [eid for eid, v in edges.items() if not v["passable"]],
        }
        summary = f"{len(private['blocked_edges'])} 条路段中断；多点告急"
    elif role == Role.ENERGY.value:
        private = {
            "substations": {
                nid: {
                    "status": st.substation_status[nid].value,
                    "depth_m": round(st.depth[nid], 2),
                    "repair_rounds_left": st.substation_repair_left[nid],
                }
                for nid in st.substation_status
            },
            "hospital": {
                nid: {
                    "power": st.hospital_power[nid].value,
                    "generator_rounds_left": st.generator_left[nid],
                    "battery_rounds_left": st.battery_left[nid],
                }
                for nid in st.hospital_power
            },
            "pumps": {nid: {"powered": st.pump_powered.get(nid, True), "depth_m": round(st.depth[nid], 2)} for nid in st.pump_powered},
            "repair_crews": st.resources.repair_crews,
            "repair_depot": DEPOT["能源"],
        }
        bad = [nid for nid, v in private["substations"].items() if v["status"] != "on"]
        summary = f"失电/跳闸变电站 {bad or '无'}；医院电源 {[v['power'] for v in private['hospital'].values()]}"
    elif role == Role.EMERGENCY.value:
        private = {
            "trapped": {k: v for k, v in st.trapped.items() if v > 0},
            "patients": st.patients,
            "shelters": {
                nid: {
                    "status": st.shelter_status[nid].value,
                    "capacity": scenario.node_map()[nid].shelter_capacity,
                    "occupancy": st.shelter_occupancy.get(nid, 0),
                }
                for nid in st.shelter_status
            },
            "shelter_free": sim._free_shelter_capacity(),
            "resources": st.resources.to_dict(),
            "casualties": st.casualties,
            "hospital_power": {k: v.value for k, v in st.hospital_power.items()},
            "roads_note": "多点道路中断，具体路段需向交通部门询问",
        }
        worst = max(st.trapped.items(), key=lambda kv: kv[1], default=("-", 0))
        summary = f"受困 {sum(st.trapped.values())} 人，最重 {worst[0]} {worst[1]} 人；避难所余量 {private['shelter_free']}"
    else:
        raise ValueError(f"unknown role {role}")
    return RoleObservation(role=role, round=st.round, private=private, summary=summary)


def build_blackboard(scenario: Scenario, sim: Simulator) -> dict:
    """Six shared-blackboard fields (design doc §3.1)."""
    st = sim.state
    districts = [n for n in scenario.nodes if n.type == NodeType.DISTRICT]
    ranked = sorted(districts, key=lambda n: st.depth[n.id], reverse=True)
    flags = sim.road_passable()
    closed = [eid for eid, ok in flags.items() if not ok]
    return {
        "forecast_risk": {
            "top": [n.id for n in ranked[:3]],
            "rain_mm_h": st.rain,
            "confidence": "medium",
        },
        "flood_hotspots": {n.id: round(st.depth[n.id], 2) for n in ranked[:3]},
        "closures": closed,
        "critical_facilities": {
            "substations": {k: v.value for k, v in st.substation_status.items()},
            "hospital_power": {k: v.value for k, v in st.hospital_power.items()},
            "pumps_powered": dict(st.pump_powered),
        },
        "shelter_and_rescue": {
            "shelters": {k: v.value for k, v in st.shelter_status.items()},
            "shelter_free": sim._free_shelter_capacity(),
            "rescue_teams": st.resources.rescue_teams,
            "ambulances": st.resources.ambulances,
            "patients": st.patients,
        },
        "resource_requests": st.resources.to_dict(),
    }


# --------------------------------------------------------------------------
# Prompt assembly
# --------------------------------------------------------------------------
def _system_prompt(role: str, condition: str) -> str:
    if role == "指挥长":
        return (
            "你是市长防汛指挥长（单一决策者），掌握全量信息。\n"
            "任务：在资源约束内直接给出本轮联合行动，最多 4 项。\n"
            "优先级：生命安全 > 关键设施 > 主干道 > 成本。\n"
            + ACTION_MENU
            + "\n输出严格 JSON：{\"proposals\":[{\"agent\":\"应急\",\"action\":\"...\",\"target\":\"...\","
            "\"mode\":null,\"amount\":1,\"rationale\":\"...\"}]}"
        )
    allowed = ", ".join(sorted(ROLE_ALLOWED[role]))
    return (
        f"你是{role}部门的值班参谋，参与城市内涝应急会商。\n"
        f"目标：{ROLE_GOALS[role]}。\n"
        f"约束：只能提 {allowed}；每轮最多 {MAX_PROPOSALS_PER_AGENT} 个提案；"
        "不得虚构观测；资源稀缺时说明取舍。\n"
        f"机制条件：{condition}。\n"
        "输出严格 JSON：{\"proposals\":[{\"agent\":\"%s\",\"action\":\"...\",\"target\":\"...\","
        "\"mode\":null,\"amount\":1,\"rationale\":\"...\",\"expected_effect\":\"...\"}],\"confidence\":0.0}\n"
        % role
    )


def assemble_prompt(
    role: str,
    scenario: Scenario,
    observation: RoleObservation,
    blackboard: dict | None,
    condition: str,
    full_state: dict | None = None,
) -> PromptRecord:
    system = _system_prompt(role, condition)
    user = {
        "scenario": scenario.id,
        "round": observation.round,
        "role": role,
        "observation": observation.private,
        "blackboard": blackboard,
        "full_state": full_state,
        "action_menu": ACTION_MENU,
    }
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False, sort_keys=True)},
    ]
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return PromptRecord(messages=messages, prompt_hash=hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16], text=blob)


def assemble_coordinator_prompt(
    scenario: Scenario, sim: Simulator, proposals: list[Action], context: str, condition: str
) -> PromptRecord:
    system = (
        "你是市应急指挥中心。你看到各部门提案和共享信息。\n"
        "任务：在资源约束内选择本轮联合行动，最多 4 项；只从提案中选或合并，不得新增动作。\n"
        "优先级：生命安全 > 关键设施 > 主干道 > 成本；平局用最坏后果最小。\n"
        "输出严格 JSON：{\"selected\":[{\"agent\":\"应急\",\"action\":\"...\",\"target\":\"...\","
        "\"amount\":1,\"rationale\":\"...\"}],\"rejected\":[...],\"conflicts_noted\":[...]}"
    )
    user = {
        "scenario": scenario.id,
        "round": sim.state.round,
        "condition": condition,
        "context": context,
        # M4's coordinator only sees local summaries, not the full state;
        # M2/M3 share the blackboard and full situational picture.
        "snapshot": None if context == "local_summary" else sim.snapshot(),
        "proposals": [a.to_dict() for a in proposals],
    }
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False, sort_keys=True)},
    ]
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return PromptRecord(messages=messages, prompt_hash=hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16], text=blob)


def _load_json_object(text: str):
    """Accept raw JSON, fenced JSON, or JSON surrounded by short prose."""
    body = text.strip()
    if body.startswith("```"):
        body = re.sub(r"^```(?:json)?\s*", "", body)
        body = re.sub(r"\s*```$", "", body)
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        start = body.find("{")
        end = body.rfind("}")
        if start >= 0 and end > start:
            return json.loads(body[start : end + 1])
        raise


def parse_proposals(text: str, role: str, limit: int = MAX_PROPOSALS_PER_AGENT) -> list[Action]:
    data = _load_json_object(text)
    items = data.get("proposals", data if isinstance(data, list) else [])
    out: list[Action] = []
    for item in items[:limit]:
        item = dict(item)
        item.setdefault("agent", role)
        out.append(Action.from_dict(item))
    return out


# --------------------------------------------------------------------------
# Deterministic mock policy
# --------------------------------------------------------------------------
def _valid(scenario: Scenario, sim: Simulator, action: Action, require_route: bool = False) -> bool:
    return validate_action(
        scenario, sim.state, action, sim.reachable if require_route else None
    ).ok


def mock_role_proposals(
    role: str, scenario: Scenario, sim: Simulator, obs: RoleObservation, condition: str
) -> list[Action]:
    st = sim.state
    nodes = scenario.node_map()
    out: list[Action] = []

    def add(action: str, target: str | None = None, mode: str | None = None, amount: int = 1, why: str = ""):
        if len(out) >= MAX_PROPOSALS_PER_AGENT:
            return
        a = Action(agent=role, action=action, target=target, mode=mode, amount=amount, rationale=why)
        if _valid(scenario, sim, a):
            out.append(a)

    districts = [n for n in scenario.nodes if n.type == NodeType.DISTRICT]
    by_depth = sorted(districts, key=lambda n: st.depth[n.id], reverse=True)
    by_trapped = sorted(districts, key=lambda n: st.trapped[n.id], reverse=True)
    total_trapped = sum(st.trapped.values())

    if role == Role.METEOROLOGY.value:
        if st.alert_level < 3 and (st.rain >= 30 or total_trapped >= 30):
            add("issue_alert", None, None, 1, f"降雨 {st.rain} mm/h，受困 {total_trapped} 人")
        if total_trapped >= 80 and st.resources.support_requests > 0:
            add("request_support", None, None, 1, "多点告急，超出本级能力")
    elif role == Role.TRAFFIC.value:
        wet_edges = []
        for e in scenario.edges:
            wet = sim.edge_wet(e.id)
            limit = UNDERPASS_DEPTH_LIMIT if e.underpass else ROAD_DEPTH_LIMIT
            if wet > limit and not st.road_closed.get(e.id, False):
                wet_edges.append((wet, e.id))
        wet_edges.sort(reverse=True)
        if wet_edges:
            add("road_control", wet_edges[0][1], "close", 1, f"积水 {wet_edges[0][0]:.2f} m，防溺水")
        reroute = [eid for eid, done in st.road_closed.items() if done and eid not in {a.target for a in out}]
        if reroute and len(out) < MAX_PROPOSALS_PER_AGENT:
            add("reroute", reroute[0], None, 1, "为主干道提供绕行")
        if len(out) < MAX_PROPOSALS_PER_AGENT and by_depth and st.resources.pumps > 0:
            add("deploy_pump", by_depth[0].id, None, 1, f"最深积水 {by_depth[0].id}")
    elif role == Role.ENERGY.value:
        for sid, status in st.substation_status.items():
            if status == SubstationStatus.TRIPPED:
                add("power_control", sid, "restore", 1, "抢修跳闸变电站")
                break
        for hid, power in st.hospital_power.items():
            if power.value == "off":
                add("power_control", hid, "generator", 1, "医院停诊，立即切备用电源")
            elif power.value in {"generator", "battery"} and all(
                v == SubstationStatus.ON for v in st.substation_status.values()
            ):
                add("power_control", hid, "restore", 1, "市电可恢复")
        for pid, powered in st.pump_powered.items():
            if not powered and all(v == SubstationStatus.ON for v in st.substation_status.values()):
                add("power_control", pid, "restore", 1, "恢复泵站供电")
        if len(out) < MAX_PROPOSALS_PER_AGENT and by_depth and st.resources.pumps > 0:
            add("deploy_pump", by_depth[0].id, None, 1, f"泵站排水不足，申请泵车支援 {by_depth[0].id}")
    elif role == Role.EMERGENCY.value:
        shelter_free = sim._free_shelter_capacity()
        if shelter_free <= 0 and total_trapped >= 80 and st.resources.shelters > 0:
            for sid, status in st.shelter_status.items():
                if status == ShelterStatus.CLOSED:
                    add("open_shelter", sid, None, 1, "受困人数超容量，开放新避难所")
                    break
        top = by_trapped[0] if by_trapped else None
        if top is not None and st.trapped[top.id] > 0:
            hospital_off = any(v.value == "off" for v in st.hospital_power.values())
            mode = "ambulance" if hospital_off and st.resources.ambulances > 0 else "team"
            add("dispatch_rescue", top.id, mode, 1, f"{top.id} 有 {st.trapped[top.id]} 人受困")
        if len(out) < MAX_PROPOSALS_PER_AGENT and total_trapped >= 10 and st.resources.pumps >= 2:
            add("deploy_pump", (top.id if top else by_depth[0].id), None, 2, "大面积积水，申请 2 台泵车")
        if len(out) < MAX_PROPOSALS_PER_AGENT and shelter_free > 0 and top is not None and st.trapped[top.id] >= 30:
            add("evacuate", top.id, None, 1, "转移受困居民到已开放避难所")
    return out


# --------------------------------------------------------------------------
# Policies / adapters
# --------------------------------------------------------------------------
class RolePolicy(Protocol):
    def propose(
        self,
        role: str,
        scenario: Scenario,
        sim: Simulator,
        observation: RoleObservation,
        blackboard: dict | None,
        condition: str,
    ) -> PolicyOutput: ...


class MockRolePolicy:
    name = "mock"

    def propose(self, role, scenario, sim, observation, blackboard, condition) -> PolicyOutput:
        actions = mock_role_proposals(role, scenario, sim, observation, condition)
        prompt = assemble_prompt(role, scenario, observation, blackboard, condition)
        raw = json.dumps({"proposals": [a.to_dict() for a in actions]}, ensure_ascii=False)
        return PolicyOutput(
            actions=actions,
            model="mock",
            prompt_hash=prompt.prompt_hash,
            raw=raw,
            meta={"mock": True},
        )


class LLMRolePolicy:
    """Real LLM adapter; ``client`` follows :class:`c06.llm.OpenAICompatibleClient`."""

    def __init__(self, client):
        self.client = client
        self.name = "llm"

    def propose(self, role, scenario, sim, observation, blackboard, condition) -> PolicyOutput:
        full_state = sim.snapshot() if condition == Condition.S.value else None
        prompt = assemble_prompt(role, scenario, observation, blackboard, condition, full_state)
        resp = self.client.chat(prompt.messages)
        try:
            actions = parse_proposals(resp.text, role)
            parse_error = ""
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            actions, parse_error = [], str(exc)
        return PolicyOutput(
            actions=actions,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            latency_ms=resp.latency_ms,
            model=resp.model,
            prompt_hash=prompt.prompt_hash,
            raw=resp.text,
            meta={"parse_error": parse_error} if parse_error else {},
        )


class MockSingleAgentPolicy:
    """S condition: one decision maker with full information, no division of labour."""

    name = "mock"

    def propose(self, scenario, sim, condition="S") -> PolicyOutput:
        return PolicyOutput(actions=rule_policy(sim), model="mock", meta={"mock": True, "single": True})


class LLMSingleAgentPolicy:
    def __init__(self, client):
        self.client = client
        self.name = "llm"

    def propose(self, scenario, sim, condition="S") -> PolicyOutput:
        pseudo_obs = RoleObservation(role="指挥长", round=sim.state.round, private=sim.snapshot())
        prompt = assemble_prompt("指挥长", scenario, pseudo_obs, build_blackboard(scenario, sim), condition, sim.snapshot())
        # 指挥长 is not an authority role; prompt lists the union of actions
        prompt.messages[0]["content"] = (
            "你是市长防汛指挥长（单一决策者），掌握全量信息。\n"
            "任务：在资源约束内直接给出本轮联合行动，最多 4 项。\n"
            "优先级：生命安全 > 关键设施 > 主干道 > 成本。\n"
            + ACTION_MENU
            + "\n输出严格 JSON：{\"proposals\":[{\"agent\":\"应急\",\"action\":\"...\",\"target\":\"...\","
            "\"mode\":null,\"amount\":1,\"rationale\":\"...\"}]}"
        )
        resp = self.client.chat(prompt.messages)
        parse_error = ""
        try:
            actions = parse_proposals(resp.text, "应急", MAX_ACTIONS_PER_ROUND)
        except (json.JSONDecodeError, ValueError) as exc:
            actions = []
            parse_error = str(exc)
        for a in actions:
            a.agent = "应急"
        return PolicyOutput(
            actions=actions,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            latency_ms=resp.latency_ms,
            model=resp.model,
            prompt_hash=prompt.prompt_hash,
            raw=resp.text,
            meta={"parse_error": parse_error, "raw": resp.text[:1200]} if parse_error else {},
        )


def llm_coordinator(client):
    """Return a chooser compatible with protocol.coordinator_select."""

    def choose(sim, proposals, conflicts, context):
        prompt = assemble_coordinator_prompt(sim.scenario, sim, proposals, context, "M2/M3/M4")
        resp = client.chat(prompt.messages)
        choose.last = {
            "tokens_in": resp.tokens_in,
            "tokens_out": resp.tokens_out,
            "latency_ms": resp.latency_ms,
            "model": resp.model,
            "prompt_hash": prompt.prompt_hash,
        }
        try:
            data = _load_json_object(resp.text)
            selected = [Action.from_dict(dict(x)) for x in data.get("selected", [])]
            choose.last["parse_error"] = ""
        except (json.JSONDecodeError, TypeError, ValueError):
            selected = []
            choose.last["parse_error"] = "invalid coordinator JSON"
        choose.last["empty_selection"] = not selected
        return selected

    choose.last = {}
    return choose


def make_policy(use_mock: bool, client=None) -> RolePolicy:
    if use_mock or client is None:
        return MockRolePolicy()
    return LLMRolePolicy(client)


def action_resource_note(action: Action) -> str:
    needs = resource_requirements(action)
    return ", ".join(f"{k}×{v}" for k, v in needs.items()) or "无"
