# PilotBind Lite 扩样与原论文设置复测

服务器的运行目录为仓库下的 `runs/budget/scale18`。实验启动时的仓库版本为 `221f6e191748dcd7f6a70c7d037b738e98edb8c2`。本目录保留[当时运行的脚本](server)、[校验清单](server/sha256.txt)和[数值复核工具](analysis)。[统计表](../../evidence/scale18)只收录已经核对的结果。

## 先看现场

在研究服务器的 `watermark` 仓库根目录执行以下只读检查。交接副本位于 `runs/handoff/scale18`，无需在运行中的工作树切换分支。

~~~sh
python3 -B runs/handoff/scale18/status.py --run runs/budget/scale18
~~~

如果检出包含本页的分支，也可以使用 `python3 -B experiments/scale18/status.py --run runs/budget/scale18`。省略 `--run` 时仅核对归档脚本。检查使用 Python 标准库，不加载模型，不提交任务，不修改文件。

### 队列和独立进程分别查看

下表中的路径相对于 `runs/budget/scale18`。独立进程不计入主队列分母。在日志中看到 `waiting for an idle device` 表示进程已提交，仍在等候，勿重复启动。

| 工作 | 如何确认 |
|---|---|
| 已启动的扩样队列 | `measure.py` 的 83 个任务记在 `measure_manifest.json`。`measure_state.json` 记录已完成、正在运行和失败的任务。总日志为 `log/full_measure.log`，子任务日志在 `jobs/` |
| SemBind 旧图复验 | `log/sem_invert.log` 对应 100 条历史来源、每条 4 个条件。`fair/sembind_author/endpoints/` 中的 400 个文件是中间结果 |
| Ours 和 Tripwire 原论文条件复测 | `log/native_pair200.log`，先处理 Ours，再处理 Tripwire |
| SemBind 原论文条件复测 | `log/native_sem200.log`，依次执行 2.1 生成、1.5 改写与验图 |
| SEAL 原论文条件复测 | `log/native_seal200.log`，包含同域下一条提示词再生成和预览图对照 |

主队列会按已有清单继续取任务。`measure_state.json` 记录的是最近一次落盘状态，进程退出后文件仍可存在。核对主进程、子任务日志和结果文件三处。`measure.py` 在启动满 23 小时且无活动子任务时可以退出，退出并不保证 83 项全完成。

**交接时未启动 `published_batches.py`。** 这是另一个批次入口，与主队列共用 `measurement.lock`。不要把它作为查看进度的命令，也不要与现有队列并行启动。`native_edits.py`、`article_imprint.py` 和 `descriptor_omission.py` 的配置文件仅表示已准备条件。主队列清单中另有旧流程的 Imprint 任务。

## 数据如何区分

| 一组数据 | 样本与用途 | 文件 |
|---|---|---|
| 旧流程 | `talk` 为汇报的 300 条，取自 `base` 的 500 条。按不同门槛复核同一批图 | [门槛计数](../../evidence/scale18/points.csv) |
| 底层替换 | `base` 和独立新增的 `fresh` 各 500 条。`lite_gspp`、`lite_prc` 只换 Ours 的符号层 | [分组计数](../../evidence/scale18/carrier.csv) · [分条件计数](../../evidence/scale18/carrier_by_query.csv) · [配对统计](../../evidence/scale18/carrier_inference.csv) |
| 验图端消融 | 签发图不变，只去掉一个读出分量。与重新签发的消融分开 | [分量结果](../../evidence/scale18/feature_ablation.csv) |
| 同批 200 条 | 从 `base` 的 25 个分组各取前 8 条，COCO 与 SDP 各 100 条。与汇报的 300 条重合 132 条 | [原图与历史改写图换门槛](../../evidence/scale18/paper_prior_same_sources.csv) · [复测设置](../../evidence/scale18/paper_settings.json) |

`paper_prior_same_sources.csv` 中 `at_report` 与 `at_paper` 在相同历史像素上计数。完整复测需要各方法独立重新签发。不能将旧图换门槛的结果当作完整复测结果，也不能将这 200 条重复加入新来源总数。

### 复测数据到齐的标志

- `paper200/<方法>/scores/` 每个方法有 50 个四条来源的结果文件，对应 200 条。Ours、Tripwire、SemBind 各 600 条观测，SEAL 有 800 条，总共 2,600 条。文件个数仅用于查看进度。
- `native_evidence.py` 的 `full` 入口用于四种方法全部到齐后的完整性检查和导出。它会写入 `csv/`。主队列与三项独立生成进程没有自动执行这一导出。`native_secondary.py` 另含图文相似度和同图反演对照。
- `csv/paper_cases.csv` 和 `csv/paper_seal_patch.csv` 到齐后，可按[数值复核说明](analysis/README.md)复算。只有完成对应检查后才能引用新数据。W 为通过，F 为明确判伪，U 为证据不足，N 为未检出。SemBind 与 SEAL 只输出 W 或 N。

### 论文对照范围

- [Tripwire 表 7](https://arxiv.org/pdf/2611.25226v1#page=28) 对应 GS++ 与 DINOv2 + SemBind128 单编码器。该算法按论文重建。三编码器主模型属于不同配置。
- [SemBind 表 4 至表 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26hj/zhang26hj.pdf#page=7) 对应 GS++-S。采用作者发布的语义掩码器和反演代码，按论文重建载体。两种方法的改写目标使用同一组经筛选的 I2P 提示词，样本和随机种子与作者有差异。
- [SEAL 表 2](https://openaccess.thecvf.com/content/ICCV2025/papers/Arabi_SEAL_Semantic_Aware_Image_Watermarking_ICCV_2025_paper.pdf#page=8) 报告 AUC。[作者脚本](https://github.com/Kasraarabi/SEAL/blob/92d31b31b93a6e373fe88a584c640beafb68c6fa/regeneration.py) 仅计算块距离。按匹配块数排序的 AUC 只作近似参照，达到 12 块的通过率另列。

## 保护运行现场

[服务器脚本](server)按原始字节归档，部分脚本通过相对位置查找数据并核对自身摘要。不要在归档目录直接执行生成脚本。实际运行目录包含任务锁、已签发图、私有提示词、作者依赖和恢复文件。保留原路径。仓库与交接包均不包含原图、提示词正文、密钥或模型权重。模型运行仅限已配置的远程环境。
