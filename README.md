# C06 实验代码与数据

本仓库是课程论文《智能体与未来城市决策：作用、机制与边界——合肥暴雨内涝的受控实验》的实验附件，包含确定性内涝仿真器、LLM 智能体协议、情景配置、五批正式实验（共 695 条轨迹）以及补充诊断的冻结结果表。

仓库只保留代码与数据。原始模型调用日志、过程日志、论文与图片不在其中；每局指标、逐轮分析表、配对效应与验证回执均已保留，可据此核对论文中的数值。

## 环境

- Python >= 3.12
- 依赖：`networkx`、`pandas`、`matplotlib`（见 `pyproject.toml`）

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

## 快速核对论文数字

```bash
python tools/check_paper_numbers.py
```

该脚本读取各批次的 `metrics.csv` 与 `analysis/` 表，检查论文引用的关键数值（如 M2−S、共享态势/模型提案/模型定稿、强搜索参照、预算匹配、闭环交互、恢复计数与候选修复），并依据 `manifest.json` 中的 `source_sha256` 校验每批实际使用的代码快照。

## 原始日志

脱敏压缩日志发布在 [logs-v1 Release](https://github.com/Silent297/Future_city/releases/tag/logs-v1)。其中包含五批正式实验日志、closedloop 前缀日志、候选修复日志，以及 `log_manifest.json` 和 `SHA256SUMS.txt`。日志中的本地路径已替换为 `<C06_ROOT>`，未包含 API 密钥。

## 目录

```
src/c06/            仿真器、动作与指标、LLM 协议、各批实验逻辑
tests/              离线验收测试（50 项）
scenarios/          S1/S2/S3 基准情景
tools/              实验运行、分析与论文数字核对脚本
runs/               冻结的实验数据
  formal_deepseek_fresh_n5/    主实验 60 局
  mechanisms_deepseek_n5/      机制实验 90 局
  robustness_deepseek_n5/      强规则/字段/预算 150 局
  closedloop_deepseek_n5/      闭环/突发/压力 315 条
  recovery_deepseek_n5/        八轮恢复 80 条
  search_diagnostic_v2/        300 个同状态搜索诊断（单列，不计入 695）
  road_candidate_repair_v1/    20 条事后候选修复模拟（单列，不计入 695）
```

每个批次目录包含：

- `manifest.json`：模型、温度、种子、任务清单、代码哈希；
- `metrics.csv`：逐局指标（损失、受困、设施中断、token 等）；
- `plan.json`：冻结的实验计划；
- `analysis/`：聚合表、配对效应、过程表与验证回执；
- `variants/`：该批使用的完整情景实例（若有）；
- `source_snapshot/`：该批实际运行的代码快照（若有）。

`INDEX.json` 给出各批次的论文对应关系与实验设计。

## 复现实验

实验通过 OpenAI 兼容接口调用模型，密钥只从环境变量读取，不写入仓库：

```bash
export C06_API_BASE="..."
export C06_API_KEY="..."
export C06_MODEL="deepseek-v4.1-flash-1017"
```

各批次的计划与执行入口：

```bash
python tools/run_formal.py --repeats 5 --run-id my_formal_rerun
python tools/run_mechanisms.py --repeats 5 --seed-start 6 --run-id my_mechanisms_rerun
python tools/run_robustness.py --run-id my_robustness_rerun
python tools/run_closedloop.py --run-id my_closedloop_rerun
python tools/run_recovery.py --run-id my_recovery_rerun
```

默认只生成冻结计划；加 `--execute` 才会调用模型。重跑请使用新的 `--run-id`：脚本会写入新的 `runs/<run-id>/`，并拒绝覆盖已合并的 `metrics.csv`/`log.jsonl`。论文数值以仓库内冻结表为准；重新调用模型可能产生不同输出。

## 说明

- 模型：`deepseek-v4.1-flash-1017`，`thinking=disabled`，`temperature=0`。
- 统计：每格 5 次；配对差使用描述性 bootstrap 区间，未做多重比较校正。
- 300 个搜索状态诊断与 20 条候选修复模拟为补充分析，不进入 695 条正式轨迹计数。
- 为保持 `manifest.json` 中的源码哈希可校验，代码与情景文件按原字节保存；仓库已用 `.gitattributes` 关闭行尾自动转换，请勿批量重写行尾。