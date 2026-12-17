# GS++ 配对试验的执行与核验

[输入与协议](protocol.md) · [比较范围和统计方法](design.md) · [任务定义](batch.py)

## 查进度

在指定 Linux 研究服务器上，工作目录为 `watermark/runs/frontier`。`batch/status.json` 中的 `running` 提供当前进程、GPU 和日志名，`failed` 记录失败步骤，`blocked` 标出依赖它们的步骤。步骤耗时不同，不能按步骤比例推算完成时间。

| 路径 | 含义 |
|---|---|
| `batch/plan.json` | 固定的执行顺序和依赖 |
| `batch/events.jsonl` | 进程开始、完成、重试与失败的 UTC 记录 |
| `logs/series_*.log` | 各任务的输出和批次进度 |
| `scores/<配置>/<阶段>/` | 每批四张图的查询摘要、原始判据与计时 |
| `calibrated_gspp.json`、`calibrated_large.json`、`calibrated.json` | 7、10、38 个配置的工作点索引 |
| `reports/gspp/tables/` | 同一 GS++ 载体上 7 种读写方式，500 对 |
| `reports/large/tables/` | 10 个配置在同样 500 个来源上的结果，独立签发方法先给描述性数据 |
| `reports/full/tables/` | 38 个配置的完整比较、全体共用的 200 对、CLIP 和计时 |
| `reports/vae100/paired.csv` | 独立列示 8 来源的解码器反演敏感性分析 |

汇报时核对 `batch/status.json` 的 `done` 包含相应的 `check_gspp`、`check_large`、`check_full` 或 `check_vae`。主要计数在 `rates.csv`，成对差值在 `pairs.csv`，无水印误报在 `negative.csv`，按来源计的风险在 `risks.csv`，逐块方向在 `blocks.csv`。比例按 0 至 1 存储。改写的正优势表示本方法误放更少。

## 执行和恢复

仅在授权服务器的研究环境里使用已校验的离线权重。准备好主协议的输入、无水印图、公共反演、辅助数据、冻结签名和模型环境变量。使用 `python -m experiments.frontier.batch runs/frontier --show` 检查执行依赖。运行时把可用 GPU UUID 存入 Bash 数组 `devices`。一次调用执行一个固定批次，所有步骤完成后退出。

```bash
python -u -m experiments.frontier.batch runs/frontier --devices "${devices[@]}"
```

CPU 用预计算的反演给 GS++ 及两个几何检测器的独立校准负例打分。正式签发和依赖深度模型的读取使用空闲 GPU。首批校准完整后才进入独立测试。EigenMark 只用隔离的辅助来源拟合，矩阵留在服务器，拟合参数摘要和三个工作点一并复核。

同一目录同时只允许一个批次写入。对出错步骤有限重试，持续失败会停止相关分支并记录，独立分支继续运行。重新执行相同入口时须保持输入、签名和步骤清单相同。已完成的步骤会跳过，重用批次时验证签名和内容。检测或数据核验故障不计为拒绝成功。

## 数值复算

在仓库根目录使用相同版本的代码、冻结参数和数字记录，无需加载生成模型。完整比较需保留对应的 `experiments/frontier/receiver.json`。以下以首批为例。

```bash
python -m experiments.frontier.archive runs/frontier/reports/gspp
python -m experiments.frontier.report runs/frontier/reports/gspp runs/frontier/reports/gspp/tables --verify
```
