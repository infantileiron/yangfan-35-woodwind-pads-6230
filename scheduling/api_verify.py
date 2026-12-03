#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端 API 核验：对本地启动的桐哨工坊工作台执行题目对应的真实业务流——
登录(分析员) → 核对种子数据集 → 提交 0.76 计算 → 轮询结果 → 读取工位分流单 →
复核员一次性签发 TS-1129-A 整支四孔（领件腿）→ 导出交接 CSV →
重复提交同一复核（重试）验证 409 且不重复派工 → 读取审计。
所有响应落盘到 scheduling/evidence/。
运行：python3 -I /workspace/scheduling/api_verify.py
"""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVID = HERE / "evidence"
DATA = HERE / "data"
OUT = HERE / "out"
EVID.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)
BASE = "http://127.0.0.1:19524/api"

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def request(method, path, token=None, body=None, raw=False):
    url = BASE + path
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
            status = resp.status
    except urllib.error.HTTPError as exc:
        content = exc.read()
        status = exc.code
    if raw:
        return status, content
    try:
        return status, json.loads(content.decode("utf-8"))
    except Exception:
        return status, {"_raw": content.decode("utf-8", errors="replace")}


def save(name, payload):
    if isinstance(payload, (bytes, str)):
        (EVID / name).write_bytes(payload if isinstance(payload, bytes) else payload.encode("utf-8"))
    else:
        (EVID / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# 1) 登录
st, analyst = request("POST", "/auth/login", body={"email": "analyst@demo.local", "password": "Yangfan-demo-2026"})
check("analyst login", st == 200 and analyst.get("token"), f"status={st} role={analyst.get('role')}")
analyst_token = analyst["token"]
st, reviewer = request("POST", "/auth/login", body={"email": "reviewer@demo.local", "password": "Yangfan-demo-2026"})
check("reviewer login", st == 200 and reviewer.get("token"), f"status={st} role={reviewer.get('role')}")
reviewer_token = reviewer["token"]

# 2) 数据集（SEED_DEMO 启动时已登记同内容种子）
st, datasets = request("GET", "/datasets", analyst_token)
save("datasets.json", datasets)
seed = next((d for d in datasets if d["name"] == "桐哨_木管音孔台架复核_2026-11-29.csv"), None)
check("seed dataset registered", st == 200 and seed is not None,
      f"status={st} count={len(datasets) if isinstance(datasets, list) else '-'} seed={seed and seed['id']} rows={seed and seed['count']}")
ds_id = seed["id"]

st, csv_bytes = request("GET", f"/datasets/{ds_id}/csv", analyst_token, raw=True)
(DATA / "api_seed_export.csv").write_bytes(csv_bytes)
import csv as _csv
import io as _io
api_rows = list(_csv.DictReader(_io.StringIO(csv_bytes.decode("utf-8-sig"))))
gen_rows = list(_csv.DictReader((DATA / "桐哨_木管音孔台架复核_2026-11-29.csv").open(encoding="utf-8")))
api_ids = {r["sample_id"] for r in api_rows}
gen_ids = {r["sample_id"] for r in gen_rows}
check("seed CSV export matches generator (rows/samples)", st == 200 and len(api_rows) == len(gen_rows) == 91
      and api_ids == gen_ids and {"TS-P01", "TS-P07", "TS-H21-1"} <= api_ids,
      f"http={st} api_rows={len(api_rows)} gen_rows={len(gen_rows)} id_set_equal={api_ids == gen_ids}")

# 3) 提交计算
run_body = {"dataset_id": ds_id, "label": "Solo11-木管音孔当班分流-0.76", "parameter": 0.76}
st, run = request("POST", "/runs", analyst_token, run_body)
save("run_submit.json", run)
check("run queued 202", st == 202 and run.get("id"), f"status={st} id={run.get('id')} status={run.get('status')}")
run_id = run["id"]

# 4) 轮询结果
final_run = None
for i in range(90):
    st, cur = request("GET", f"/runs/{run_id}", analyst_token)
    if cur.get("status") in ("succeeded", "failed"):
        final_run = cur
        break
    time.sleep(1)
save("run_result.json", final_run or {"timeout": True})
check("run succeeded", final_run and final_run.get("status") == "succeeded",
      f"status={final_run and final_run.get('status')} error={final_run and final_run.get('error')}")

official_decisions = {r["sample_id"]: r["decision"] for r in (final_run or {}).get("result", {}).get("rows", [])}
expected = {"TS-P01": "例行气密复测", "TS-P02": "重做皮垫居中", "TS-P03": "复查音孔座平面",
            "TS-P04": "检查皮垫回弹", "TS-P05": "重做气密台架", "TS-P06": "双工序人工复核",
            "TS-P07": "重做皮垫居中"}
check("official decisions match plan engine", official_decisions == expected, json.dumps(official_decisions, ensure_ascii=False))
metrics = (final_run or {}).get("result", {}).get("metrics", [])
save("run_metrics.json", metrics)
check("held-out balanced accuracy 0.91667", any(m.get("value") == 0.91667 for m in metrics), json.dumps(metrics, ensure_ascii=False))

# 5) 签发前工位分流单
st, bench_before = request("GET", f"/domain/tone-hole-bench/{run_id}", analyst_token)
save("bench_before_review.json", bench_before)
check("bench endpoint before review", st == 200 and len(bench_before.get("stations", [])) == 6, f"status={st}")

# 6) 复核签发：领件腿（TS-1129-A 整支四孔，与 plan_R1_final 一致）
review_payload = json.loads((OUT / "review_payload.json").read_text(encoding="utf-8"))
st, review = request("POST", f"/runs/{run_id}/review", reviewer_token, review_payload)
save("review_approve.json", {"http_status": st, "response": review})
check("review approve A-bundle 201", st == 201 and review.get("decision") == "approve"
      and review.get("samples") == ["TS-P01", "TS-P02", "TS-P03", "TS-P04"], f"status={st} resp={json.dumps(review, ensure_ascii=False)[:300]}")

# 7) 签发后工位单：approved_jobs / approved_minutes
st, bench_after = request("GET", f"/domain/tone-hole-bench/{run_id}", analyst_token)
save("bench_after_approve.json", bench_after)
station_approved = {s["station"]: {"jobs": s["approved_jobs"], "minutes": s["approved_minutes"],
                                    "suggestions": s["suggestions"]} for s in bench_after.get("stations", [])}
save("station_approved_summary.json", station_approved)
expect_approved = {
    "复测台": (["TS-P01"], 3),
    "皮垫座校准台": (["TS-P02"], 14),
    "音孔座量测台": (["TS-P03"], 16),
    "皮垫更换台": (["TS-P04"], 15),
    "气密台": ([], 0),
    "总检双工位": ([], 0),
}
ok_approved = all(station_approved.get(st_, {}).get("jobs") == jobs and station_approved[st_]["minutes"] == mins
                 for st_, (jobs, mins) in expect_approved.items())
check("approved jobs/minutes per station (A bundle)", ok_approved, json.dumps(station_approved, ensure_ascii=False))

# 8) 交接 CSV
st, handoff = request("GET", f"/runs/{run_id}/handoff.csv", reviewer_token, raw=True)
(DATA / "handoff_TS-1129-A.csv").write_bytes(handoff)
handoff_text = handoff.decode("utf-8-sig")
check("handoff CSV contains 4 signed holes", st == 200 and all(s in handoff_text for s in ["TS-P01", "TS-P02", "TS-P03", "TS-P04"])
      and "TS-P05" not in handoff_text and "TS-P06" not in handoff_text and "TS-P07" not in handoff_text,
      f"http={st} lines={len(handoff_text.splitlines())}")

# 9) 重试同一领件提交（模拟网络重试）→ 必须 409，且不产生第二条复核/派工
st_retry, retry_body = request("POST", f"/runs/{run_id}/review", reviewer_token, review_payload)
save("review_retry_409.json", {"http_status": st_retry, "response": retry_body})
check("claim retry rejected 409 (no duplicate dispatch)", st_retry == 409, f"status={st_retry} body={json.dumps(retry_body, ensure_ascii=False)[:200]}")

st, reviews = request("GET", "/reviews", reviewer_token)
save("reviews_list.json", reviews)
run_reviews = [r for r in reviews if r.get("run_id") == run_id] if isinstance(reviews, list) else []
check("exactly one review record for run", len(run_reviews) == 1, f"reviews_for_run={len(run_reviews)}")

# 10) 审计
st, audit = request("GET", "/audit", analyst_token)
save("audit_recent.json", audit)
actions = [e.get("action") for e in audit] if isinstance(audit, list) else []
check("audit trail has queue/success/review", st == 200 and "run_queued" in actions
      and "run_succeeded" in actions and "review_approve" in actions,
      json.dumps(actions[:12], ensure_ascii=False))

# 11) 权限负向：分析员不能签发
st, forbidden = request("POST", f"/runs/{run_id}/review", analyst_token,
                        {**review_payload, "samples": ["TS-P01"]})
check("analyst cannot sign (403)", st == 403, f"status={st}")

summary = {
    "base_url": BASE, "run_id": run_id, "dataset_id": ds_id,
    "official_decisions": official_decisions,
    "station_approved": station_approved,
    "retry_status": st_retry,
    "reviews_for_run": len(run_reviews),
    "checks": checks,
    "all_passed": all(c["ok"] for c in checks),
}
save("api_flow_summary.json", summary)
print("\n=== API FLOW SUMMARY ===")
print(json.dumps({"run_id": run_id, "all_passed": summary["all_passed"],
                  "passed": sum(c["ok"] for c in checks), "total": len(checks)}, ensure_ascii=False))
if not summary["all_passed"]:
    raise SystemExit(1)
