#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
桐哨工坊 · Solo-BingwuYear-11 当班分流排班引擎
================================================
严格复用 /workspace/backend 仓库内的真实业务管线：
  - src.business.demo.demo_rows            权威种子数据（固定种子 352026，21 支历史乐器 + 今日 2 支 / 7 孔）
  - src.business.bench.prepare_bench       整支分组与口径校验
  - src.business.classifier.fit           仅用 15 支拟合乐器拟合 StandardScaler + LSQR 收缩 LDA
  - src.business.algorithm.analyze        minimum_posterior=0.76 的官方分流决策
  - src.business.work_orders.STATIONS      六工位名称与每孔标准工时（唯一工时来源）

本脚本在官方结果之上完成题目要求的排班层：
  1) 用 6 支整支留出乐器（TS-H16..TS-H21，24 孔）校准“分因概率”——混淆矩阵 / 分工位直派错派率 / 分层风险；
  2) 估计 7 个当班孔“模型直派”与“闸门后安排”的错工位风险；
  3) 读取 shift_board.json 的各台剩余工时，按“先最大化接收乐器数、再最小化误派风险”做枚举优化；
  4) 执行皮垫座校准台减班后的重排（已领件 TS-P02 照做并从新额度扣工时，同支同班硬约束）；
  5) 生成领件+重排原子清单与幂等台账，重试不重复派工；
  6) 输出 CSV/JSON 与 Markdown 底稿。

运行：python3 -I /workspace/scheduling/plan.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent / "backend"
sys.path.insert(0, str(BACKEND))

from src.business.algorithm import analyze  # noqa: E402
from src.business.bench import CAUSES, prepare_bench  # noqa: E402
from src.business.classifier import fit  # noqa: E402
from src.business.demo import demo_rows  # noqa: E402
from src.business.disposition import (  # noqa: E402
    ACTIONS, MANUAL, MATERIAL, NORMAL, RETEST, SEAT, LEVEL,
)
from src.business.measurements import feature_vector  # noqa: E402
from src.business.profile import PROFILE  # noqa: E402
from src.business.work_orders import STATIONS  # noqa: E402
from src.utils.csv_data import render_csv  # noqa: E402

OUT = HERE / "out"
LEDGER = HERE / "ledger"
DATA = HERE / "data"
for _d in (OUT, LEDGER, DATA):
    _d.mkdir(parents=True, exist_ok=True)

CST = timezone(timedelta(hours=8))
SCENARIO_NOW = "2026-11-29T09:30:00+08:00"
THRESHOLD = 0.76

# 与 src/business/disposition.py 完全一致的物理核对阈值
T_REPEAT_DELTA = 4.0
T_OPPOSITE = 22.0
T_RECOVERY = 5.0
T_FLAT = 38.0
T_REBOUND_HIGH = 60.0
T_LEAK = 7.0


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def write_csv(path: Path, rows: list[dict], keys: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False), encoding="utf-8")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def jeffreys(err: int, n: int) -> float:
    """Jeffreys 平滑的经验错误率（小样本不确定性的保守报告）。"""
    return (err + 0.5) / (n + 1.0)


def evidence_metrics(row: dict) -> dict:
    initial, recovery, opposite, avg_light, flatness, rebound = feature_vector(row)
    repeat_delta = abs(row["leak_idle_sccm"] - row["leak_repeat_sccm"])
    idle = float(row["leak_idle_sccm"])
    repeat = float(row["leak_repeat_sccm"])
    return {
        "initial_avg_leak": round(initial, 3),
        "load_recovery": round(recovery, 3),
        "opposite_gap_um": round(opposite, 3),
        "avg_gap_um": round(avg_light, 3),
        "rim_flatness_um": float(flatness),
        "pad_rebound_pct": float(rebound),
        "repeat_difference_sccm": round(repeat_delta, 3),
        "normal_supported": idle <= T_LEAK and repeat <= T_LEAK,
        "seat_supported": opposite >= T_OPPOSITE and recovery >= T_RECOVERY,
        "level_supported": flatness >= T_FLAT,
        "material_supported": rebound < T_REBOUND_HIGH,
        "repeat_unstable": repeat_delta > T_REPEAT_DELTA,
    }


# --------------------------------------------------------------------------- #
# 1) 权威数据 + 官方管线
# --------------------------------------------------------------------------- #
def load_pipeline():
    rows = demo_rows()
    seed_csv = render_csv(rows, [c["key"] for c in PROFILE["columns"]])
    (DATA / PROFILE["seed_name"]).write_text(seed_csv, encoding="utf-8")

    analysis = analyze(rows, THRESHOLD)
    official = {r["sample_id"]: r for r in analysis["rows"]}

    # 与 profile.json verification 断言一致的硬核对
    expect = {
        "TS-P02": ("decision", "重做皮垫居中"),
        "TS-P03": ("decision", "复查音孔座平面"),
        "TS-P04": ("decision", "检查皮垫回弹"),
        "TS-P05": ("decision", "重做气密台架"),
        "TS-P06": ("decision", "双工序人工复核"),
    }
    for sid, (key, val) in expect.items():
        assert official[sid][key] == val, (sid, official[sid][key], val)
    assert official["TS-P02"]["opposite_gap_um"] >= 30
    assert official["TS-P05"]["repeat_difference_sccm"] >= 8

    fitting, holdout, candidates = prepare_bench(rows)
    model, balanced, recalls = fit(fitting, holdout)
    classes = [str(c) for c in model.classes_]

    def score_rows(data):
        probs = model.predict_proba([feature_vector(r) for r in data])
        out = []
        for row, sc in zip(data, probs):
            order = sorted(range(len(sc)), key=lambda i: (-float(sc[i]), classes[i]))
            top, second = order[0], order[1]
            out.append({
                "row": row,
                "scores": {classes[i]: round(float(sc[i]), 6) for i in range(len(classes))},
                "top_cause": classes[top],
                "top_prob": float(sc[top]),
                "second_cause": classes[second],
                "margin": float(sc[top] - sc[second]),
            })
        return out

    return {
        "rows": rows, "analysis": analysis, "official": official,
        "fitting": fitting, "holdout": holdout, "candidates": candidates,
        "model": model, "classes": classes, "balanced": balanced, "recalls": dict(zip(CAUSES, recalls)),
        "holdout_scored": score_rows(holdout), "candidate_scored": score_rows(candidates),
        "seed_csv_path": DATA / PROFILE["seed_name"],
    }


# --------------------------------------------------------------------------- #
# 2) 整支留出校准：混淆矩阵 / 分因概率 / 分层风险
# --------------------------------------------------------------------------- #
def calibrate(pipe):
    classes = pipe["classes"]
    holdout_scored = pipe["holdout_scored"]

    confusion = {t: {p: 0 for p in classes} for t in CAUSES}
    held_records = []
    for item in holdout_scored:
        row = item["row"]
        true = row["confirmed_cause"]
        pred = item["top_cause"]
        confusion[true][pred] += 1
        ev = evidence_metrics(row)
        held_records.append({
            "sample_id": row["sample_id"],
            "instrument": row["instrument"],
            "true_cause": true,
            "pred_cause": pred,
            "correct": true == pred,
            "model_confidence": round(item["top_prob"], 4),
            "margin": round(item["margin"], 4),
            **ev,
        })

    # 分因（按真实原因）留出召回 / 漏派去向
    cause_recall = {}
    for cause in CAUSES:
        total = sum(confusion[cause].values())
        correct = confusion[cause][cause]
        miss_to = {p: n for p, n in confusion[cause].items() if p != cause and n}
        cause_recall[cause] = {
            "n_held": total, "correct": correct,
            "recall": round(correct / total, 4),
            "miss_risk": round((total - correct) / total, 4),
            "miss_routes": miss_to,
        }

    # 分工位（按模型直派的预测原因 → 工位）的“直派错工位率”
    station_cal = {}
    for cause in CAUSES:
        action = ACTIONS[cause]
        station, minutes = STATIONS[action]
        n_col = sum(confusion[t][cause] for t in CAUSES)          # 该原因被直派的孔数
        err = n_col - confusion[cause][cause]                      # 其中真实原因不是它
        station_cal[station] = {
            "action": action, "cause": cause, "standard_minutes": minutes,
            "direct_dispatched": n_col, "correct": confusion[cause][cause],
            "misroute": err,
            "raw_misroute_risk": round(err / n_col, 4) if n_col else None,
            "jeffreys_risk": round(jeffreys(err, n_col), 4) if n_col else None,
            "error_modes": [r["sample_id"] for r in held_records
                            if r["pred_cause"] == cause and not r["correct"]],
        }

    # 音孔座量测台的实测分层（唯一出现错派的工位）
    level_routed = [r for r in held_records if r["pred_cause"] == "音孔座不平"]
    strong_flat = [r for r in level_routed if r["rim_flatness_um"] >= 70]
    mid_rim_mimic = [r for r in level_routed if 38 <= r["rim_flatness_um"] < 70]
    strata = {
        "LEVEL_all": {"n": len(level_routed), "errors": sum(not r["correct"] for r in level_routed),
                      "risk_raw": round(sum(not r["correct"] for r in level_routed) / len(level_routed), 4)},
        "LEVEL_strong_flat_rim_ge70": {
            "n": len(strong_flat), "errors": sum(not r["correct"] for r in strong_flat),
            "samples": [r["sample_id"] for r in strong_flat],
            "risk_raw": round(sum(not r["correct"] for r in strong_flat) / len(strong_flat), 4) if strong_flat else None,
            "risk_jeffreys": round(jeffreys(sum(not r["correct"] for r in strong_flat), len(strong_flat)), 4),
        },
        "LEVEL_mid_rim_38_70_mimic": {
            "n": len(mid_rim_mimic), "errors": sum(not r["correct"] for r in mid_rim_mimic),
            "samples": [r["sample_id"] for r in mid_rim_mimic],
            "true_causes": [r["true_cause"] for r in mid_rim_mimic],
            "risk_raw": round(sum(not r["correct"] for r in mid_rim_mimic) / len(mid_rim_mimic), 4) if mid_rim_mimic else None,
        },
        "SEAT_evidence_supported": {
            "n": len([r for r in held_records if r["pred_cause"] == "皮垫座偏心" and r["seat_supported"]]),
            "errors": sum(not r["correct"] for r in held_records
                          if r["pred_cause"] == "皮垫座偏心" and r["seat_supported"]),
        },
        "NORMAL_evidence_supported": {
            "n": len([r for r in held_records if r["pred_cause"] == "正常密封" and r["normal_supported"]]),
            "errors": sum(not r["correct"] for r in held_records
                          if r["pred_cause"] == "正常密封" and r["normal_supported"]),
        },
        "MATERIAL_evidence_supported": {
            "n": len([r for r in held_records if r["pred_cause"] == "皮垫材料失效" and r["material_supported"]]),
            "errors": sum(not r["correct"] for r in held_records
                          if r["pred_cause"] == "皮垫材料失效" and r["material_supported"]),
        },
    }

    return {
        "confusion": confusion,
        "held_records": held_records,
        "cause_recall": cause_recall,
        "station_calibration": station_cal,
        "strata": strata,
        "balanced_accuracy": round(float(pipe["balanced"]), 5),
        "recalls": pipe["recalls"],
        "instrument_grouping": "拟合=TS-H01..TS-H15（15 支/60 孔）；留出=TS-H16..TS-H21（6 支/24 孔），乐器不跨阶段",
    }


# --------------------------------------------------------------------------- #
# 3) 当班 7 孔的风险画像 + 候选安排
# --------------------------------------------------------------------------- #
def build_hole_profiles(pipe, cal):
    official = pipe["official"]
    scored_by_id = {item["row"]["sample_id"]: item for item in pipe["candidate_scored"]}
    rows_by_id = {r["sample_id"]: r for r in pipe["candidates"]}
    station_cal = cal["station_calibration"]

    profiles = []
    for sid in [f"TS-P{i:02d}" for i in range(1, 8)]:
        row = rows_by_id[sid]
        off = official[sid]
        sc = scored_by_id[sid]
        ev = evidence_metrics(row)
        model_cause = off["suggested_cause"]
        raw_action = ACTIONS[model_cause]
        raw_station, raw_minutes = STATIONS[raw_action]
        gate_action = off["decision"]
        gate_station, gate_minutes = STATIONS[gate_action]

        raw_cal = station_cal[raw_station]
        # 证据分层后的孔级校准风险：raw=分层原始错派率（排班成本），smooth=Jeffreys（不确定性报告）
        if raw_station == "音孔座量测台":
            if ev["level_supported"] and ev["rim_flatness_um"] >= 70:
                stratum = cal["strata"]["LEVEL_strong_flat_rim_ge70"]
                hole_risk_raw = float(stratum["risk_raw"]) if stratum["risk_raw"] is not None else 0.0
                hole_risk = stratum["risk_jeffreys"]
                risk_basis = f"强平面偏差层(rim≥70、四向近对称)：留出 {stratum['n']} 孔 {stratum['errors']} 错，孔级错派率 0；Jeffreys 平滑风险 {hole_risk}"
            elif ev["level_supported"]:
                hole_risk_raw = raw_cal["raw_misroute_risk"]
                hole_risk = raw_cal["jeffreys_risk"]
                risk_basis = "平面证据达标但落在 38–70μm 混合信号层（留出错派模式所在层），用工位单元格校准风险 2/8=0.25"
            else:
                hole_risk_raw = 1.0
                hole_risk = 1.0
                risk_basis = "平面实测不支持量测台（rim<38），模型直派不可行"
        elif raw_station == "皮垫座校准台" and ev["seat_supported"]:
            hole_risk_raw = 0.0
            hole_risk = station_cal["皮垫座校准台"]["jeffreys_risk"]
            risk_basis = f"偏心证据齐全层：留出直派校准台 4/4 正确，孔级错派率 0；Jeffreys 平滑风险 {hole_risk}"
        elif raw_station == "复测台" and ev["normal_supported"]:
            hole_risk_raw = 0.0
            hole_risk = station_cal["复测台"]["jeffreys_risk"]
            risk_basis = f"正常密封证据齐全层：留出直派复测台 6/6 正确，孔级错派率 0；Jeffreys 平滑风险 {hole_risk}"
        elif raw_station == "皮垫更换台" and ev["material_supported"]:
            hole_risk_raw = 0.0
            hole_risk = station_cal["皮垫更换台"]["jeffreys_risk"]
            risk_basis = f"回弹降低证据层：留出直派更换台 6/6 正确，孔级错派率 0；Jeffreys 平滑风险 {hole_risk}"
        else:
            hole_risk_raw = raw_cal["raw_misroute_risk"] if raw_cal["raw_misroute_risk"] is not None else 0.5
            hole_risk = raw_cal["jeffreys_risk"] if raw_cal["jeffreys_risk"] is not None else 0.5
            risk_basis = "证据与模型类不完全一致，采用工位单元格校准风险"

        profiles.append({
            "sample_id": sid,
            "instrument": row["instrument"],
            "tone_hole": row["tone_hole"],
            "raw_measurements": {k: row[k] for k in (
                "leak_idle_sccm", "leak_repeat_sccm", "leak_loaded_sccm",
                "gap_n_um", "gap_e_um", "gap_s_um", "gap_w_um",
                "rim_flatness_um", "pad_rebound_pct")},
            "evidence": ev,
            "model_top_cause": model_cause,
            "model_confidence": off["confidence"],
            "cause_margin": off["cause_margin"],
            "model_scores": sc["scores"],
            "raw_direct_action": raw_action,
            "raw_direct_station": raw_station,
            "raw_direct_minutes": raw_minutes,
            "raw_cell_misroute_risk": raw_cal["raw_misroute_risk"],
            "hole_risk_stratum_raw": round(hole_risk_raw, 4),
            "hole_calibrated_risk": round(hole_risk, 4),
            "risk_basis": risk_basis,
            "gate_decision": gate_action,
            "gate_station": gate_station,
            "gate_minutes": gate_minutes,
            "official_row": off,
        })
    return profiles


def build_options(profiles, risk_policy: str = "stratified"):
    """每个孔的候选安排。主选=仓库闸门决策（实测核对后的安排）；容量受限时才启用总检兜底；
    模型直派对照仅在证据支持且未被重复性规则阻断时才可作为排班选项。
    risk_policy:
      stratified（基准）——闸门主选成本取证据分层后的留出原始错派率（P03 强平面层 0/6→0）；
      cell_conservative（对照）——取工位单元格边际错派率（量测台 0.25），总检兜底残余风险 0.02。
    """
    options_by_id: dict[str, list[dict]] = {}
    for p in profiles:
        sid = p["sample_id"]
        ev = p["evidence"]
        opts: list[dict] = []
        if p["gate_decision"] in (MANUAL, RETEST):
            gate_risk = 0.0
        elif risk_policy == "cell_conservative":
            gate_risk = float(p["raw_cell_misroute_risk"] or 0.0)
        else:
            gate_risk = float(p["hole_risk_stratum_raw"])

        # 主选：官方闸门决策
        opts.append({
            "option_id": f"{sid}::GATE::{p['gate_decision']}",
            "sample_id": sid, "action": p["gate_decision"],
            "station": p["gate_station"], "minutes": p["gate_minutes"],
            "route": "evidence_gate", "selectable": True,
            "risk_cost": gate_risk,
            "label": f"闸门主选→{p['gate_station']}（{p['gate_minutes']}分钟）",
        })

        # 模型裸直派对照（P05/P06 与闸门不同）
        if p["raw_direct_action"] != p["gate_decision"]:
            supported = {
                ACTIONS["正常密封"]: ev["normal_supported"],
                ACTIONS["皮垫座偏心"]: ev["seat_supported"],
                ACTIONS["音孔座不平"]: ev["level_supported"],
                ACTIONS["皮垫材料失效"]: ev["material_supported"],
            }[p["raw_direct_action"]]
            blocked_reason = ""
            selectable = supported
            if p["gate_decision"] == RETEST and ev["repeat_unstable"]:
                selectable = False
                blocked_reason = f"复测差 {ev['repeat_difference_sccm']}sccm>{T_REPEAT_DELTA}，重复性失稳，按工序必须先回气密台重做，裸直派{ p['raw_direct_station']}本班阻断"
            elif p["gate_decision"] == MANUAL and not supported:
                blocked_reason = "四项物理核对均不支持该直派工位（与留出中 TS-H18-4/TS-H21-1 的错派模式同类）"
            opts.append({
                "option_id": f"{sid}::RAW::{p['raw_direct_action']}",
                "sample_id": sid, "action": p["raw_direct_action"],
                "station": p["raw_direct_station"], "minutes": p["raw_direct_minutes"],
                "route": "raw_model_direct", "selectable": selectable,
                "risk_cost": p["raw_cell_misroute_risk"] if p["raw_cell_misroute_risk"] is not None else 0.5,
                "label": f"模型裸直派→{p['raw_direct_station']}（校准错派率 {p['raw_cell_misroute_risk']}）",
                "blocked_reason": blocked_reason,
            })

        # 总检双工位人工复核兜底（仅对有原因工位主选的孔，作为容量溢出/风险缓解的备选）
        if p["gate_decision"] not in (MANUAL, RETEST):
            opts.append({
                "option_id": f"{sid}::FALLBACK::{MANUAL}",
                "sample_id": sid, "action": MANUAL,
                "station": STATIONS[MANUAL][0], "minutes": STATIONS[MANUAL][1],
                "route": "manual_fallback", "selectable": True,
                "risk_cost": 0.0 if risk_policy == "stratified" else 0.02,
                "label": f"容量/风险兜底→{STATIONS[MANUAL][0]}双工序复核（{STATIONS[MANUAL][1]}分钟"
                         + ("；人工复核为安全通道，风险成本0，排序靠后由‘复核件数最少’ tie-break" if risk_policy == "stratified"
                            else "；保守政策残余风险先验0.02") + "）",
            })
        options_by_id[sid] = opts
    return options_by_id


# --------------------------------------------------------------------------- #
# 4) 字典序排班优化（枚举；7 孔规模可全枚举）
# --------------------------------------------------------------------------- #
def optimize(board: dict, revision_key: str, profiles, options_by_id,
              fixed_claims: dict[str, dict], force_assign: set[str] | None = None,
              deduct_claimed: bool = True):
    """
    返回该班额版本下的最优排班。
    fixed_claims: {sample_id: claim_record} 已领件固定（P02）。
    deduct_claimed=True（题述正确口径）：已领件工时从该版新额度扣除，未领件可用=新额度-已领。
    deduct_claimed=False：错误对照口径（已领件不占新额度），仅用于敏感性演示。
    force_assign: 因同支同班且已有领件而必须本班排完的孔（TS-1129-A 其余孔）。
    """
    rev = board["revisions"][revision_key]
    quota = dict(rev["remaining_minutes"])
    claimed_minutes = defaultdict(int)
    for sid, claim in fixed_claims.items():
        claimed_minutes[claim["station"]] += int(claim["minutes"])
    capacity = {s: int(quota.get(s, 0)) - (claimed_minutes.get(s, 0) if deduct_claimed else 0)
                for s in quota}

    by_inst = defaultdict(list)
    for p in profiles:
        by_inst[p["instrument"]].append(p["sample_id"])
    inst_of = {p["sample_id"]: p["instrument"] for p in profiles}

    choice_sets = {}
    for p in profiles:
        sid = p["sample_id"]
        if sid in fixed_claims:
            claim = fixed_claims[sid]
            choice_sets[sid] = [{
                "option_id": f"{sid}::CLAIMED", "sample_id": sid, "action": claim["action"],
                "station": claim["station"], "minutes": int(claim["minutes"]),
                "route": "claimed_fixed", "selectable": True, "risk_cost": 0.0,
                "label": f"已领件固定→{claim['station']}",
            }]
        else:
            choice_sets[sid] = [o for o in options_by_id[sid] if o["selectable"]]

    force_assign = force_assign or set()
    results = []

    # 每个未固定孔：选择一个选项；B 支允许整体 defer。A 支（含已领 P02）强制全部 assigned。
    free_ids = [sid for sid in choice_sets if sid not in fixed_claims]
    b_ids = set(by_inst["TS-1129-B"])
    a_ids = set(by_inst["TS-1129-A"])

    def evaluate(assign: dict[str, dict], deferred: set[str]):
        usage = defaultdict(int)        # 未领决策件的工时（受 capacity 约束）
        total_usage = defaultdict(int)  # 含已领固定件的本站总工时（用于结果展示）
        risk = 0.0
        manual_jobs = 0
        for sid, opt in assign.items():
            total_usage[opt["station"]] += opt["minutes"]
            if sid not in fixed_claims:
                usage[opt["station"]] += opt["minutes"]
            risk += float(opt["risk_cost"])
            if opt["action"] == MANUAL:
                manual_jobs += 1
        cap_ok = all(usage[s] <= capacity[s] + 1e-9 for s in usage)
        # 同支同班硬约束：每支要么全 assigned（固定领件也算），要么整支 deferred
        bundle_ok = True
        accepted_insts = 0
        for inst, ids in by_inst.items():
            assigned_here = {sid for sid in ids if sid in assign}
            deferred_here = {sid for sid in ids if sid in deferred}
            claimed_here = {sid for sid in ids if sid in fixed_claims}
            if assigned_here | claimed_here == set(ids):
                accepted_insts += 1
            elif deferred_here == set(ids) and not claimed_here:
                pass  # 整支留班，合法
            else:
                bundle_ok = False
        # A 支已有领件 → 不允许整支 defer
        if any(sid in deferred for sid in a_ids):
            bundle_ok = False
        # force_assign 必须在 assign 中
        if any(sid not in assign for sid in force_assign):
            bundle_ok = False
        return {
            "assign": assign, "deferred": sorted(deferred), "usage": dict(usage),
            "total_usage": dict(total_usage),
            "capacity": capacity, "cap_ok": cap_ok, "bundle_ok": bundle_ok,
            "accepted_instruments": accepted_insts, "risk_sum": round(risk, 4),
            "manual_jobs": manual_jobs, "total_minutes": sum(o["minutes"] for o in assign.values()),
        }

    # 枚举：B 支整体 defer 或全分配；A 支自由选择（但强制分配）
    a_free = [sid for sid in a_ids if sid not in fixed_claims]
    b_free = [sid for sid in b_ids if sid not in fixed_claims]

    def enum_choices(ids, idx, current, sink):
        if idx == len(ids):
            sink.append(dict(current))
            return
        sid = ids[idx]
        for opt in choice_sets[sid]:
            current[sid] = opt
            enum_choices(ids, idx + 1, current, sink)
        current.pop(sid, None)

    a_choices: list[dict] = []
    enum_choices(a_free, 0, {}, a_choices)
    b_choices: list[dict] = []
    enum_choices(b_free, 0, {}, b_choices)

    candidates_plans = []
    fixed_assign = {sid: choice_sets[sid][0] for sid in fixed_claims}
    # 情形一：B 整支留班
    for ac in a_choices:
        assign = dict(fixed_assign)
        assign.update(ac)
        ev = evaluate(assign, set(b_ids))
        if ev["cap_ok"] and ev["bundle_ok"]:
            candidates_plans.append(ev)
    # 情形二：B 整支同班分配
    for ac in a_choices:
        for bc in b_choices:
            assign = dict(fixed_assign)
            assign.update(ac)
            assign.update(bc)
            ev = evaluate(assign, set())
            if ev["cap_ok"] and ev["bundle_ok"]:
                candidates_plans.append(ev)

    if not candidates_plans:
        raise RuntimeError("未找到任何可行排班（模型/约束有误）")

    # 字典序：接收乐器数最大 → 风险和最小 → 人工复核件数最少 → 总工时最小 → sample 顺序稳定
    def sort_key(ev):
        return (-ev["accepted_instruments"], ev["risk_sum"], ev["manual_jobs"],
                ev["total_minutes"], tuple(sorted(ev["assign"])))
    best = sorted(candidates_plans, key=sort_key)[0]
    best["revision"] = revision_key
    best["revision_as_of"] = rev["as_of"]
    best["n_feasible_plans"] = len(candidates_plans)
    return best


def plan_to_rows(plan, profiles):
    pmap = {p["sample_id"]: p for p in profiles}
    rows = []
    for sid in sorted(plan["assign"]):
        opt = plan["assign"][sid]
        p = pmap[sid]
        rows.append({
            "sample_id": sid,
            "instrument": p["instrument"],
            "tone_hole": p["tone_hole"],
            "assigned_station": opt["station"],
            "action": opt["action"],
            "minutes": opt["minutes"],
            "route": opt["route"],
            "calibrated_risk": opt["risk_cost"],
            "model_top_cause": p["model_top_cause"],
            "gate_decision": p["gate_decision"],
            "option_id": opt["option_id"],
            "submission_class": "已领件" if opt["route"] == "claimed_fixed" else "本班新领件",
        })
    for sid in plan["deferred"]:
        p = pmap[sid]
        rows.append({
            "sample_id": sid,
            "instrument": p["instrument"],
            "tone_hole": p["tone_hole"],
            "assigned_station": "留到下一班",
            "action": p["gate_decision"],
            "minutes": p["gate_minutes"],
            "route": "deferred_bundle",
            "calibrated_risk": p["hole_risk_stratum_raw"],
            "model_top_cause": p["model_top_cause"],
            "gate_decision": p["gate_decision"],
            "option_id": "-",
            "submission_class": "未领件/留班",
        })
    return rows


# --------------------------------------------------------------------------- #
# 5) 减班重排结论 + 留班缘由
# --------------------------------------------------------------------------- #
DEFER_REASONS = {
    "TS-P07": (
        "TS-1129-B·旁键孔：实测强支持皮垫座偏心（对径差 31.5μm≥22、加载减漏恢复 14.0≥5、平面仅 17μm、回弹 84%），"
        "唯一实测支持的工位是皮垫座校准台（14 分钟）。该台 09:25 减班后新额度 20 分钟，已领件 TS-P02 照做并扣 14 分钟，"
        "未领件可用仅 6 分钟 < 14；改派总检双工位需再占 12 分钟，而该台仅剩 12 分钟且必须留给四项证据全冲突的 TS-P06；"
        "音孔座量测台（平面 17<38）、皮垫更换台（回弹 84≥60）、复测台（双次泄漏 20>7）、气密台（复测差 0）均无实测支持，按规则不排。"
    ),
    "TS-P06": (
        "TS-1129-B·下节主孔：模型虽以 0.99997 后验指向音孔座不平，但物理核对全部冲突/不足——平面偏差 27μm<38（量测台不支持）、"
        "平均对径差仅 1.5μm 且加载减漏不构成偏心、回弹 80%≥60（更换台不支持材料失效）、原压/复测泄漏 18>7（复测台不支持正常密封）；"
        "与整支留出中 TS-H18-4/TS-H21-1『偏心带孔座磨损、模型裸直派量测台错派』为同一风险族，只能进总检双工序人工复核（12 分钟）。"
        "减班后总检双工位余额恰为 12 分钟，排下 TS-P06 后无位再收同支 TS-P07。"
    ),
    "TS-P05": (
        "TS-1129-B·上节主孔：原压 18.0 与复测 27.0 差 9.0sccm（>4），复测失稳，按工序必须先回气密台重做（5 分钟，气密台余额 40 充足）；"
        "其偏心证据本身成立（对径差 33.0、恢复 15.0），复测稳定后需再上皮垫座校准台居中。但它与 TS-P06/TS-P07 同属 TS-1129-B，"
        "题设要求同支待修孔同班交接；在 P07 因校准台减班无位、P06 占满总检额度的情况下，不能把 P05 单独提前派发，整支随 B 留到下一班优先处理。"
    ),
}

NEXT_SHIFT_PLAN = [
    {"order": 1, "sample_id": "TS-P05", "instrument": "TS-1129-B", "next_station": "气密台",
     "job": "重做气密台架并取得稳定复测（≤4sccm 差）", "minutes": 5, "then": "稳定后重算分流，转皮垫座校准台做皮垫居中（14 分钟）"},
    {"order": 2, "sample_id": "TS-P06", "instrument": "TS-1129-B", "next_station": "总检双工位",
     "job": "双工序人工复核：对照历史拆检经验表，重点鉴别皮垫座偏心伴孔座磨损（留出校准错派族）", "minutes": 12,
     "then": "按复核结论签发皮垫座校准台或音孔座量测台"},
    {"order": 3, "sample_id": "TS-P07", "instrument": "TS-1129-B", "next_station": "皮垫座校准台",
     "job": "皮垫居中（对径差 31.5μm、恢复 14.0 证据齐全）", "minutes": 14,
     "then": "若校准台仍未恢复额度，凭实测证据走总检双工位复核位（需与 P06 合计 24 分钟额度）"},
    {"order": 4, "sample_id": "TS-1129-B", "instrument": "TS-1129-B", "next_station": "整支交接",
     "job": "三孔同班交接、同班完工关闭，禁止拆支跨班", "minutes": 31, "then": "下一班开班第一优先接收"},
]


# --------------------------------------------------------------------------- #
# 6) 原子提交清单 + 幂等台账
# --------------------------------------------------------------------------- #
def build_manifest(board, final_plan, plan_rows, cal, profiles):
    claim_samples = [r["sample_id"] for r in plan_rows if r["submission_class"] in ("已领件", "本班新领件")]
    claim_rows = [r for r in plan_rows if r["sample_id"] in claim_samples]
    replan_deferred = [r for r in plan_rows if r["route"] == "deferred_bundle"]

    payload = {
        "manifest_type": "dispatch_claim_and_replan_atomic",
        "board_id": board["board_id"],
        "scenario_now": SCENARIO_NOW,
        "threshold": THRESHOLD,
        "plan_revision": "R1_after_reduction",
        "idempotency_key": None,  # 下面计算
        "claim_leg": {
            "description": "领件（复核签发→工位派工）：本班完整接收的乐器 TS-1129-A 全部 4 孔",
            "review_endpoint": "POST /api/runs/{run_id}/review  decision=approve",
            "samples": claim_samples,
            "jobs": [{
                "job_id": f"WO-{r['sample_id']}", "sample_id": r["sample_id"],
                "instrument": r["instrument"], "station": r["assigned_station"],
                "action": r["action"], "minutes": r["minutes"],
                "claim_state": "preclaimed_09:12" if r["submission_class"] == "已领件" else "new_in_batch_09:30",
            } for r in claim_rows],
            "station_minutes": dict(sorted(_station_minutes(claim_rows).items())),
            "exactly_once_guarantee": "后端 Review 每 run 仅一条（lookup+唯一约束 IntegrityError→409）；samples 去重；重复提交同一复核返回 409，不产生第二张交接单/第二次派工",
        },
        "replan_leg": {
            "description": "减班重排：未领件按 R1 新额度重优化；TS-1129-B 整支留到下一班",
            "capacity_R1_available_for_unclaimed": final_plan["capacity"],
            "usage_R1_unclaimed": final_plan["usage"],
            "usage_R1_total_incl_claimed": final_plan["total_usage"],
            "accepted_instruments": final_plan["accepted_instruments"],
            "deferred": [{
                "sample_id": s, "instrument": "TS-1129-B",
                "reason": DEFER_REASONS[s],
            } for s in final_plan["deferred"]],
            "next_shift_sequence": NEXT_SHIFT_PLAN,
        },
        "calibration_summary": {
            "heldout_balanced_accuracy": cal["balanced_accuracy"],
            "heldout_recalls": cal["recalls"],
            "station_misroute": {s: {"raw_risk": v["raw_misroute_risk"], "errors": v["misroute"], "n": v["direct_dispatched"],
                                     "error_modes": v["error_modes"]} for s, v in cal["station_calibration"].items()},
        },
        "rule_checks": {
            "same_instrument_same_shift": "TS-1129-A 四孔全排（含 09:12 已领 P02）；TS-1129-B 三孔整支留班，无拆支",
            "max_instruments_first": "R1 可行方案中最多接收 1 支（A）；B 在新额度下无可行整支方案",
            "risk_then": "A 各孔均走实测支持的闸门工位；唯一高校准风险工位（量测台 2/8）上的 P03 属强平面证据层（留出 6/6），保留直派并登记观察",
            "unsupported_station_excluded": "P06 的四个裸直派工位全部证据不支持→总检；P07 不向量测/更换/复测/气密强派",
            "claimed_deduction": "TS-P02 14 分钟从皮垫座校准台 R1 新额度 20 扣除，剩余可用 6 分钟",
            "atomic_submit": "claim_leg 与 replan_leg 同清单同键提交；重试命中幂等台账直接返回原回执",
        },
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload["idempotency_key"] = "DISP-" + sha256_text(canonical)[:16]
    payload["manifest_hash"] = sha256_text(canonical)
    return payload


def _station_minutes(rows):
    m = defaultdict(int)
    for r in rows:
        m[r["assigned_station"]] += int(r["minutes"])
    return dict(m)


def submit_with_ledger(manifest: dict, ledger_path: Path) -> dict:
    """幂等提交：同一 idempotency_key 的重试只返回首次回执，不重复派工。"""
    ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {"entries": {}}
    key = manifest["idempotency_key"]
    now = datetime.now(CST).isoformat(timespec="seconds")
    if key in ledger["entries"]:
        entry = ledger["entries"][key]
        entry["retry_count"] = entry.get("retry_count", 0) + 1
        entry["last_retry_at"] = now
        ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"deduplicated": True, "idempotency_key": key,
                "receipt": entry["receipt"], "retry_count": entry["retry_count"],
                "note": "命中幂等键：返回首次提交回执，未重复派工"}
    receipt = {
        "status": "accepted_atomic",
        "submitted_at_scenario": manifest["scenario_now"],
        "recorded_at": now,
        "claim_samples": manifest["claim_leg"]["samples"],
        "claim_job_count": len(manifest["claim_leg"]["jobs"]),
        "deferred_samples": [d["sample_id"] for d in manifest["replan_leg"]["deferred"]],
        "dispatch_refs": [j["job_id"] for j in manifest["claim_leg"]["jobs"]],
    }
    ledger["entries"][key] = {"manifest_hash": manifest["manifest_hash"], "first_submitted_at": now,
                              "retry_count": 0, "receipt": receipt}
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"deduplicated": False, "idempotency_key": key, "receipt": receipt, "retry_count": 0}


# --------------------------------------------------------------------------- #
# 7) 敏感性分析（班额假设变化时结论如何变化）
# --------------------------------------------------------------------------- #
def sensitivity(board, profiles, options_by_id):
    claimed = {c["sample_id"]: c for c in board["claimed_jobs"]}
    scenarios = []

    def run_variant(name, quota_overrides=None, deduct=True, note=""):
        b = json.loads(json.dumps(board, ensure_ascii=False))
        if quota_overrides:
            b["revisions"]["R1_after_reduction"]["remaining_minutes"].update(quota_overrides)
        plan = optimize(b, "R1_after_reduction", profiles, options_by_id, claimed,
                        force_assign={"TS-P01", "TS-P03", "TS-P04"}, deduct_claimed=deduct)
        rows = plan_to_rows(plan, profiles)
        scenarios.append({
            "scenario": name, "note": note,
            "accepted_instruments": plan["accepted_instruments"],
            "dispatched": [r["sample_id"] + "→" + r["assigned_station"] for r in rows if r["route"] != "deferred_bundle"],
            "deferred": plan["deferred"],
            "capacity_R1_available": plan["capacity"],
        })

    run_variant("S1 基准（校准台减班28→20，P02扣14；总检12）",
                note="题述规则的基准演算")
    run_variant("S2 不减班（校准台维持28）",
                quota_overrides={"皮垫座校准台": 28},
                note="P07 主选校准台 14 ≤ 28-14(P02)=14，B 整支可接收")
    run_variant("S3 减班但已领工时不从新额度扣（错误口径对照）",
                quota_overrides={"皮垫座校准台": 20}, deduct=False,
                note="若错误地不扣 P02：未领件校准台可用 20≥14，P07 留校准台，B 可接收——证明‘工时从新额度扣’是结论开关")
    run_variant("S4 总检余额扩到24",
                quota_overrides={"总检双工位": 24},
                note="P07 校准台无位时可与 P06 各占 12 分钟总检位，B 可整支接收")
    run_variant("S5 总检减到0（总检台完全接不下）",
                quota_overrides={"总检双工位": 0},
                note="P06 无任何可行工位，B 仍整支留班（绑定原因变为总检无额度）")

    # S6：风险口径对照——不用证据分层、一律采用工位单元格边际错派率
    cell_options = build_options(profiles, risk_policy="cell_conservative")
    b = json.loads(json.dumps(board, ensure_ascii=False))
    plan6 = optimize(b, "R1_after_reduction", profiles, cell_options, claimed,
                     force_assign={"TS-P01", "TS-P03", "TS-P04"}, deduct_claimed=True)
    rows6 = plan_to_rows(plan6, profiles)
    scenarios.append({
        "scenario": "S6 保守风险政策（量测台一律按单元格 0.25 计风险，允许 P03 升级总检）",
        "note": "A 支仍接收、B 仍整支留班；但 A 内 P03 会因风险成本低于总检残余先验而改排总检双工位——"
                "基准方案采用证据分层（P03 属强平面层 6/6）并按 08:52 既定派工保留量测台。",
        "accepted_instruments": plan6["accepted_instruments"],
        "dispatched": [r["sample_id"] + "→" + r["assigned_station"] for r in rows6 if r["route"] != "deferred_bundle"],
        "deferred": plan6["deferred"],
        "capacity_R1_available": plan6["capacity"],
    })
    return scenarios


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    board = json.loads((HERE / "shift_board.json").read_text(encoding="utf-8"))
    pipe = load_pipeline()
    cal = calibrate(pipe)
    profiles = build_hole_profiles(pipe, cal)
    options_by_id = build_options(profiles)

    # ---- 输出校准与风险表 ----
    conf_rows = []
    for t in CAUSES:
        row = {"true_cause": t}
        for p in CAUSES:
            row[f"pred_{p}"] = cal["confusion"][t][p]
        row["n"] = sum(cal["confusion"][t].values())
        conf_rows.append(row)
    write_csv(OUT / "calibration_confusion.csv", conf_rows,
              ["true_cause", *[f"pred_{c}" for c in CAUSES], "n"])

    station_rows = []
    for st, v in cal["station_calibration"].items():
        station_rows.append({
            "station": st, "direct_cause": v["cause"], "action": v["action"],
            "standard_minutes": v["standard_minutes"],
            "direct_dispatched_n": v["direct_dispatched"], "correct_n": v["correct"],
            "misroute_n": v["misroute"], "raw_misroute_risk": v["raw_misroute_risk"],
            "jeffreys_risk": v["jeffreys_risk"], "error_sample_ids": ";".join(v["error_modes"]),
        })
    write_csv(OUT / "calibration_risk_by_station.csv", station_rows,
              ["station", "direct_cause", "action", "standard_minutes", "direct_dispatched_n",
               "correct_n", "misroute_n", "raw_misroute_risk", "jeffreys_risk", "error_sample_ids"])

    hole_rows = []
    for p in profiles:
        hole_rows.append({
            "sample_id": p["sample_id"], "instrument": p["instrument"], "tone_hole": p["tone_hole"],
            "model_top_cause": p["model_top_cause"], "confidence": p["model_confidence"],
            "margin": p["cause_margin"],
            "repeat_delta": p["evidence"]["repeat_difference_sccm"],
            "opposite_gap": p["evidence"]["opposite_gap_um"],
            "rim_flatness": p["evidence"]["rim_flatness_um"],
            "pad_rebound": p["evidence"]["pad_rebound_pct"],
            "load_recovery": p["evidence"]["load_recovery"],
            "raw_direct_station": p["raw_direct_station"],
            "raw_cell_misroute_risk": p["raw_cell_misroute_risk"],
            "hole_risk_stratum_raw": p["hole_risk_stratum_raw"],
            "hole_calibrated_risk_jeffreys": p["hole_calibrated_risk"],
            "risk_basis": p["risk_basis"],
            "gate_decision": p["gate_decision"], "gate_station": p["gate_station"],
            "gate_minutes": p["gate_minutes"],
        })
    write_csv(OUT / "hole_risk.csv", hole_rows, list(hole_rows[0].keys()))

    held_rows = [{k: r[k] for k in (
        "sample_id", "instrument", "true_cause", "pred_cause", "correct", "model_confidence",
        "margin", "repeat_difference_sccm", "opposite_gap_um", "rim_flatness_um",
        "pad_rebound_pct", "load_recovery", "seat_supported", "level_supported",
        "material_supported", "normal_supported", "repeat_unstable")} for r in cal["held_records"]]
    write_csv(OUT / "heldout_calibration_records.csv", held_rows, list(held_rows[0].keys()))

    # ---- 两个版本的优化 ----
    fixed_claims = {c["sample_id"]: c for c in board["claimed_jobs"]}
    plan_r0 = optimize(board, "R0_initial", profiles, options_by_id, {}, force_assign=set())
    plan_r1 = optimize(board, "R1_after_reduction", profiles, options_by_id, fixed_claims,
                       force_assign={"TS-P01", "TS-P03", "TS-P04"})

    rows_r0 = plan_to_rows(plan_r0, profiles)
    rows_r1 = plan_to_rows(plan_r1, profiles)
    write_csv(OUT / "plan_R0_initial.csv", rows_r0,
              ["sample_id", "instrument", "tone_hole", "assigned_station", "action", "minutes",
               "route", "calibrated_risk", "model_top_cause", "gate_decision", "option_id", "submission_class"])
    write_csv(OUT / "plan_R1_final.csv", rows_r1,
              ["sample_id", "instrument", "tone_hole", "assigned_station", "action", "minutes",
               "route", "calibrated_risk", "model_top_cause", "gate_decision", "option_id", "submission_class"])

    board_rows = []
    for rev_key in ("R0_initial", "R1_after_reduction"):
        rev = board["revisions"][rev_key]
        for st, mins in rev["remaining_minutes"].items():
            claimed_here = sum(c["minutes"] for c in board["claimed_jobs"] if c["station"] == st and rev_key == "R1_after_reduction")
            board_rows.append({"revision": rev_key, "as_of": rev["as_of"], "station": st,
                               "quota_minutes": mins, "claimed_deducted_minutes": claimed_here,
                               "available_for_unclaimed": mins - claimed_here})
    write_csv(OUT / "station_board.csv", board_rows,
              ["revision", "as_of", "station", "quota_minutes", "claimed_deducted_minutes", "available_for_unclaimed"])

    sens = sensitivity(board, profiles, options_by_id)
    write_json(OUT / "sensitivity.json", sens)

    manifest = build_manifest(board, plan_r1, rows_r1, cal, profiles)
    write_json(OUT / "submission_manifest.json", manifest)
    receipt1 = submit_with_ledger(manifest, LEDGER / "submission_ledger.json")
    receipt2 = submit_with_ledger(manifest, LEDGER / "submission_ledger.json")  # 模拟重试
    write_json(OUT / "submit_receipts.json", {"first": receipt1, "retry": receipt2})

    # 供 API 验证脚本使用的复核请求体（领件腿）
    review_payload = {
        "decision": "approve",
        "samples": manifest["claim_leg"]["samples"],
        "note": ("Solo-11 当班分流：按整支留出校准风险与各台剩余工时排班，签发 TS-1129-A 整支四孔"
                 "（P01 复测台/P02 皮垫座校准台 09:12 已领/P03 量测台/P04 更换台）；"
                 "皮垫座校准台减班后 TS-1129-B 整支（P05/P06/P07）留至下一班，缘由见分流结果。"),
    }
    write_json(OUT / "review_payload.json", review_payload)
    run_payload = {"name": PROFILE["seed_name"], "parameter": THRESHOLD, "label": "Solo11-木管音孔当班分流-0.76"}
    # CSV 由 API 导入时使用；种子数据已由 SEED_DEMO 登记（同哈希去重），此处仅留请求模板
    write_json(OUT / "run_request_template.json", run_payload)

    summary = {
        "balanced_accuracy": cal["balanced_accuracy"],
        "recalls": cal["recalls"],
        "confusion": cal["confusion"],
        "station_calibration": {s: {k: v[k] for k in ("raw_misroute_risk", "misroute", "direct_dispatched", "error_modes")}
                                for s, v in cal["station_calibration"].items()},
        "plan_R0": {"accepted_instruments": plan_r0["accepted_instruments"],
                    "rows": rows_r0, "usage": plan_r0["usage"], "total_usage": plan_r0["total_usage"],
                    "capacity": plan_r0["capacity"],
                    "risk_sum": plan_r0["risk_sum"], "n_feasible": plan_r0["n_feasible_plans"]},
        "plan_R1": {"accepted_instruments": plan_r1["accepted_instruments"],
                    "rows": rows_r1, "usage": plan_r1["usage"], "total_usage": plan_r1["total_usage"],
                    "capacity": plan_r1["capacity"],
                    "risk_sum": plan_r1["risk_sum"], "n_feasible": plan_r1["n_feasible_plans"],
                    "deferred_reasons": DEFER_REASONS},
        "manifest_key": manifest["idempotency_key"],
        "ledger_retry_deduplicated": receipt2["deduplicated"],
        "sensitivity": sens,
    }
    write_json(OUT / "summary.json", summary)

    # ---- 控制台摘要 ----
    print("== 模型/校准 ==")
    print("balanced", cal["balanced_accuracy"], "recalls", {k: round(v, 3) for k, v in cal["recalls"].items()})
    print("confusion", json.dumps(cal["confusion"], ensure_ascii=False))
    print("station risk", {s: v["raw_misroute_risk"] for s, v in cal["station_calibration"].items()})
    print("\n== R0 班初方案 ==")
    for r in rows_r0:
        print(f'  {r["sample_id"]} {r["instrument"]} -> {r["assigned_station"]:<10} {r["minutes"]:>2}min risk={r["calibrated_risk"]} [{r["route"]}]')
    print("  capacity available (unclaimed)", plan_r0["capacity"])
    print("  usage free", plan_r0["usage"], "total incl claims", plan_r0["total_usage"])
    print("  accepted instruments", plan_r0["accepted_instruments"], "feasible plans", plan_r0["n_feasible_plans"])
    print("\n== R1 减班重排最终方案 ==")
    for r in rows_r1:
        print(f'  {r["sample_id"]} {r["instrument"]} -> {r["assigned_station"]:<10} {r["minutes"]:>2}min risk={r["calibrated_risk"]} [{r["route"]}/{r["submission_class"]}]')
    print("  capacity available (unclaimed)", plan_r1["capacity"])
    print("  usage free", plan_r1["usage"], "total incl claimed", plan_r1["total_usage"])
    print("  accepted instruments", plan_r1["accepted_instruments"], "deferred", plan_r1["deferred"])
    print("\n== 幂等提交 ==")
    print("key", manifest["idempotency_key"], "first dedup?", receipt1["deduplicated"], "retry dedup?", receipt2["deduplicated"],
          "retry_count", receipt2["retry_count"])
    print("\nOutputs in", OUT)


if __name__ == "__main__":
    main()
