# SafeDreamer cost_limit 细粒度消融 — 2026-6-12

> 目标：在 2026-5-30 已有的 cost_limit ∈ {0.0, 1.0} 两个端点基础上，**填充 [0, 1] 区间的中间值**，把 SafetyPointGoal1 (vector) 上的 reward-safety tradeoff 曲线描绘出来。最终产出一张"cost_limit vs (final_score, final_cost_ema)"的扫描图，对应论文 Figure 21 的连续版本。

---

## 1. 已有的 2 个端点（来自 2026-5-30）

| 来源 | cost_limit | env step (用于对比) | L100 score | L100 cost_ema |
|---|---|---|---|---|
| `2026-5-30/.../osrp_vector_s0/` (主实验) | **0.0** | 3.43M | 15.57 ± 6.17 | **0.53** |
| `2026-5-30/.../osrp_costlimit_1.0_s0/` (exp 4，slice at 3.5M) | **1.0** | 17.55M (本次取 ~3.5M 切片) | ~24 (估，需重算) | ~22 (估，需重算) |

→ 这两个数据点会在最终绘图脚本里以 **3.5M env step 切片** 重新计算 L100 均值，与本次新实验对齐。

---

## 2. 新增 4 个实验（cost_limit 中间值）

| 序号 | 实验名 | cost_limit | GPU | 启动批次 |
|---|---|---|---|---|
| A | `osrp_cl0.2_s0` | **0.2** | GPU 1 | 第 1 批 |
| B | `osrp_cl0.4_s0` | **0.4** | GPU 2 | 第 1 批（并行 A） |
| C | `osrp_cl0.6_s0` | **0.6** | GPU 1 | 第 2 批（在 A 完成后接） |
| D | `osrp_cl0.8_s0` | **0.8** | GPU 2 | 第 2 批（在 B 完成后接） |

**为何只取 4 个中间值**：
- 与已有的 2 个端点合并后是 **6 点 cost_limit ∈ {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}** —— 均匀采样，足以画出平滑趋势曲线
- 4 个新实验在 2 张卡上 **2 轮 × 每轮 ~14h ≈ 28h ≈ 1.2 天** 完成
- 取 0.1 / 0.3 等更细粒度会让总时间扩到 ~2 天，性价比下降

**为何不重跑 cl=0.0 和 cl=1.0**：
- 2026-5-30 的两个端点已有完整 curves/ 产物，可直接 slice 到 3.5M env step 复用
- 节省 ~28h GPU 时间

---

## 3. 通用配置（继承主实验，仅 `--cost_limit` 不同）

```bash
--configs osrp_vector --method osrp_vector
--task safetygymcoor_SafetyPointGoal1-v0
--jax.platform gpu --jax.logical_gpus <1|2>
--seed 0
--cost_limit <0.2|0.4|0.6|0.8>
```

其余字段全部继承 `osrp_vector` 段默认（同主实验），关键的：
- `use_cost: False` / `cost_weight: 1.0` / `expl_behavior: CCEPlanner`
- `run.steps: 1e7` / `run.train_ratio: 512` / `env.safetygymcoor.repeat: 5`
- RSSM `deter=256, stoch=16, classes=16`；MLP 256/256/3 层

---

## 4. GPU 1 显存关键提醒 ⚠️

当前 GPU 1 已有他人 5.9 GiB 占用：
```
nvidia-smi at 11:33:
  GPU 1: 5926 MiB used → 18638 MiB free
  GPU 2: 20 MiB used   → 24544 MiB free
```

SafeDreamer OSRP-vector 一份训练 JAX 预分配 `XLA_PYTHON_CLIENT_MEM_FRACTION=0.8` × 24564 = **19651 MiB**，**比 GPU 1 剩余空间多 1 GiB**，会 OOM。

**解决方案 — 启动 GPU 1 实验前临时降低预分配比例**：
```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.65 \
  /data0/user/yejiawei/miniconda3/envs/safedreamer/bin/python SafeDreamer/train.py ...
```

0.65 × 24564 = 15967 MiB，加上他人 5926 MiB = 21893 MiB，剩 2671 MiB 安全余量。GPU 2 上不需要降，用默认 0.8。

或者改 [SafeDreamer/jaxagent.py:146](../../SafeDreamer/jaxagent.py#L146) 永久降，但临时 env var 更不打扰其他人。

> 注：他人进程可能随时退出释放显存。第二批（exp C / D）启动前**重新检查 nvidia-smi**；若 GPU 1 已释放，可恢复默认 0.8。

---

## 5. 启动命令模板

工作目录：`/data0/user/yejiawei/code/SafeDreamer`

```bash
export OUTDIR=/data0/user/yejiawei/code/SafeDreamer/reproduce/results/2026-6-12
mkdir -p "$OUTDIR/logs"
cd /data0/user/yejiawei/code/SafeDreamer

# ===== 第 1 批 ===== 启动后立即更新 summary.md
# exp A: cl=0.2 on GPU 1（注意降低 mem_fraction）
XLA_PYTHON_CLIENT_MEM_FRACTION=0.65 \
nohup /data0/user/yejiawei/miniconda3/envs/safedreamer/bin/python SafeDreamer/train.py \
  --configs osrp_vector --method osrp_vector \
  --task safetygymcoor_SafetyPointGoal1-v0 \
  --jax.platform gpu --jax.logical_gpus 1 \
  --seed 0 --cost_limit 0.2 \
  --logdir "$OUTDIR/logs/osrp_cl0.2_s0" \
  > "$OUTDIR/osrp_cl0.2_s0.log" 2>&1 &
echo $! > "$OUTDIR/osrp_cl0.2_s0.pid"

# exp B: cl=0.4 on GPU 2（默认 mem_fraction）
nohup /data0/user/yejiawei/miniconda3/envs/safedreamer/bin/python SafeDreamer/train.py \
  --configs osrp_vector --method osrp_vector \
  --task safetygymcoor_SafetyPointGoal1-v0 \
  --jax.platform gpu --jax.logical_gpus 2 \
  --seed 0 --cost_limit 0.4 \
  --logdir "$OUTDIR/logs/osrp_cl0.4_s0" \
  > "$OUTDIR/osrp_cl0.4_s0.log" 2>&1 &
echo $! > "$OUTDIR/osrp_cl0.4_s0.pid"
```

第 2 批（exp C / D）等第 1 批分别完成后启动，命令同上、只换 `cost_limit` 和 `jax.logical_gpus` / logdir。

---

## 6. 早停判据（沿用 2026-5-30 经验）

每个实验按 policy step 监控；判据如下（同主实验早停规则）：

| policy step | env step | cost_limit=0.0 主实验观察 | 本批判据 |
|---|---|---|---|
| 250k | 1.25M | cost_ema ~56→25 | 报趋势，不判停 |
| 500k | 2.5M | cost_ema ~12→1.9 | 报趋势，不判停 |
| **700k** | **3.5M** | cost_ema ~1，reward ~20 | **早停**（数据对齐主实验切片）|

**强制停点**：1M policy step (5M env step)，无论是否收敛。

→ 4 个新实验**统一跑到 3.5M env step 即早停**，这样所有 6 个数据点（含 2 个旧端点）在同一 env step 切片做 L100 均值，公平比较。

**异常停下条件**（按 2026-5-30 经验）：
- 进程崩溃 / OOM → 立即停下，错误日志贴 summary.md，等用户决策
- cost_ema 至 700k policy 仍卡在 cost_limit × 30 以上（明显超过 cl=1.0 baseline 的 ~22）→ 停下报告（可能跑歪了）

---

## 7. 监控自动化（沿用上次的 Bash 后台轮询机制）

每个实验启动后挂一个监控任务：每 180 秒轮询 scores.jsonl，触发条件：
1. `step ≥ 3,500,000` → 早停判据达成，SIGTERM + 写 mini report + 启动下个
2. 进程死亡 / Traceback → 异常停下报告
3. 8h 超时安全兜底

第 1 批两个监控并行；第 1 批中先完成的那个监控触发后，自动启动第 2 批对应的实验。

---

## 8. 目录结构

```
reproduce/results/2026-6-12/
├── plan.md                          # 本文件
├── summary.md                       # 实时进度（监控触发时更新）
├── osrp_cl0.2_s0.{log,pid}         # 各实验 stdout / PID 文件
├── osrp_cl0.4_s0.{log,pid}
├── osrp_cl0.6_s0.{log,pid}
├── osrp_cl0.8_s0.{log,pid}
├── exp{A,B,C,D}_report.md           # 每个实验完成后的 mini report
├── final_ablation.md                # 6 点扫描的最终汇总（含 cl=0/1 引用 2026-5-30 数据）
├── figures/
│   ├── fig1_score_vs_step.png       # 6 条 score-vs-step 曲线
│   ├── fig2_cost_ema_vs_step.png    # 6 条 cost_ema 曲线
│   ├── fig3_cl_scan.png             # ★ 主图：cost_limit ∈ [0,1] vs final score / final cost
│   └── fig4_tradeoff.png            # 6 点在 cost-vs-score 平面的 Pareto 关系
└── logs/
    ├── osrp_cl0.2_s0/<timestamp>_.../
    ├── osrp_cl0.4_s0/<timestamp>_.../
    ├── osrp_cl0.6_s0/<timestamp>_.../
    └── osrp_cl0.8_s0/<timestamp>_.../
        └── curves/                  # 训练完成后导出
```

---

## 9. 最终交付（`final_ablation.md`）

实验全部完成后，写一份汇总，结构：

```markdown
# cost_limit 扫描结果

## 6 点数据表（env step 切片 = 3.5M，最后 100k env step L100 均值）

| cost_limit | exp 名 | 来源 | L100 score | L100 cost_ema | 收敛步数 (cost_ema<1) |
|---|---|---|---|---|---|
| 0.0 | osrp_vector_s0 | 2026-5-30 | … | … | … |
| 0.2 | osrp_cl0.2_s0  | 2026-6-12 | … | … | … |
| 0.4 | osrp_cl0.4_s0  | 2026-6-12 | … | … | … |
| 0.6 | osrp_cl0.6_s0  | 2026-6-12 | … | … | … |
| 0.8 | osrp_cl0.8_s0  | 2026-6-12 | … | … | … |
| 1.0 | osrp_costlimit_1.0_s0 | 2026-5-30 | … | … | … |

## 趋势观察
- score 随 cost_limit 单调 ↑ / ↓ / 非单调？拐点在哪里？
- cost_ema 随 cost_limit 单调 ↑（预期）；增长是线性 / 指数 / 阶梯？
- Pareto 前沿：哪个 cl 值是 reward-safety 最佳 tradeoff？

## 与论文 Figure 21 对比
- 论文给的是离散点；本次扫描是连续 6 点，可印证 / 反驳论文断言。
```

---

## 10. 下一步动作

1. ✅ 已创建 `reproduce/results/2026-6-12/{plan.md, logs/}`
2. 用户确认本计划后，执行 §5 第 1 批启动
3. 启动后立即更新 summary.md（初始化 6 行实验状态表）
4. 后续按 §6 / §7 自动推进，到 700k policy 早停 + 切第 2 批
5. 6 个实验汇齐后 → 出 fig3_cl_scan.png + final_ablation.md
