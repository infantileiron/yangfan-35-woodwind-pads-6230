# scheduling/ — 桐哨工坊 Solo-BingwuYear-11 当班分流排班包

在仓库 `../backend`（桐哨木管音孔分流工作台）的真实计算管线之上，完成题述排班层：
整支留出校准分因概率 → 各孔直派错工位风险 → 按各台剩余工时与同支同班约束排班
→ 先最大化接收乐器数、再最小化误派风险 → 皮垫座校准台减班后重排未领件 →
领件+重排原子清单与幂等提交。

主交付文档：**`../分流结果.md`**（工作区根目录）。

## 文件

| 路径 | 作用 |
|---|---|
| `shift_board.json` | 班台剩余工时（R0/R1 两版）、减班事件、09:12 已领件 TS-P02、排班硬规则。**排班输入参数，可改表重算** |
| `plan.py` | 主引擎：调用 `src.business.*` 真实模型/决策 → 混淆校准 → 孔级风险 → 全枚举字典序优化 → R0/R1 方案 → 敏感性 S1–S6 → 原子清单 + 幂等台账 |
| `api_verify.py` | 对本地运行的 FastAPI 工作台做端到端核验（登录/数据集/计算/复核签发/工位单/交接 CSV/重试 409/审计/权限），16 项断言 |
| `data/桐哨_木管音孔台架复核_2026-11-29.csv` | 由 `demo.demo_rows()` 渲染的权威 91 行种子数据 |
| `data/api_seed_export.csv` | 从运行中 API 导出的同一数据版本（91 行，样本集合一致） |
| `data/handoff_TS-1129-A.csv` | 经 API 复核签发的 TS-1129-A 四孔交接单 |
| `out/*.csv|json` | 校准表、风险表、R0/R1 方案、敏感性、原子清单、复核载荷、回执、汇总 |
| `ledger/submission_ledger.json` | 幂等台账：键 `DISP-6368806a997943b4`，首次提交 + 1 次重试被去重 |
| `evidence/` | API 核验原始响应、`api_flow_summary.json`（16/16 通过）、服务日志、plan 控制台输出 |

## 复现

```bash
# 1) 纯分析与排班（只需仓库依赖：numpy/scipy/scikit-learn）
python3 -I /workspace/scheduling/plan.py

# 2) 起本地工作台（镜像内已装 PostgreSQL15/Redis 二进制与全部 wheel）
mkdir -p /tmp/solo11-state/pgdata /workspace/scheduling/artifacts
/usr/lib/postgresql/15/bin/initdb -D /tmp/solo11-state/pgdata -U studio \
  --auth-local=trust --auth-host=trust --encoding=UTF8 --locale=C.UTF-8
/usr/lib/postgresql/15/bin/pg_ctl -D /tmp/solo11-state/pgdata \
  -l /workspace/scheduling/evidence/postgres.log \
  -o "-p 18024 -k /tmp/solo11-state" start
createdb -h 127.0.0.1 -p 18024 -U studio workbench
redis-server --port 6379 --bind 127.0.0.1 --daemonize yes \
  --dir /tmp/solo11-state --logfile /workspace/scheduling/evidence/redis.log \
  --save "" --appendonly no

# 环境变量（也可写入 /tmp/solo11-state/runtime.env）
export DATABASE_URL=postgresql+psycopg://studio@127.0.0.1:18024/workbench
export REDIS_URL=redis://127.0.0.1:6379/0
export JWT_SECRET=solo11-local-jwt-secret-at-least-32-chars-abcdef
export JWT_ISSUER=yangfan-35-woodwind-pads
export ARTIFACTS_DIR=/workspace/scheduling/artifacts SEED_DEMO=true
export PYTHONPATH=/workspace/backend

# 3) API 与 worker（两个后台进程）
(cd /workspace/backend && python3 -m uvicorn src.main:app --host 127.0.0.1 --port 19524) &
(cd /workspace/backend && python3 -m src.worker) &

# 4) 端到端核验
python3 -I /workspace/scheduling/api_verify.py
```

演示账号（README 约定）：`analyst@demo.local / reviewer@demo.local / viewer@demo.local`，
密码 `Yangfan-demo-2026`。

## 关键结论

- 整支留出（TS-H16～H21，24 孔）平衡准确率 0.91667；唯一错派模式为 2 个真实“皮垫座偏心”
  （TS-H18-4、TS-H21-1，偏心伴孔座磨损）被裸直派到音孔座量测台 → 该工位直派错派率 2/8=0.25，
  其余原因工位 0 错。
- 基准班表（校准台减班 28→20、已领 TS-P02 扣 14、总检仅 12）下，R1 最优解：
  **本班完整接收 TS-1129-A 四孔**（P01 复测台 3′、P02 校准台 14′已领、P03 量测台 16′、P04 更换台 15′）；
  **TS-1129-B 整支 P05/P06/P07 留到下一班**（理由与接续序列见 `../分流结果.md` 第六、七节）。
- 敏感性 S1–S6 表明“接 A 留 B”由减班扣额＋总检单位＋同支同班锁定；S3 证明若错误地不扣已领工时，
  B 支即可全接——“工时从新额度里扣”是结论开关。
