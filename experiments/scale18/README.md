# PilotBind Lite 扩样与原论文设置复测

服务器的运行目录为仓库下的 `runs/budget/scale18`。实验启动时的仓库版本为 `221f6e191748dcd7f6a70c7d037b738e98edb8c2`。本目录保留[当时运行的脚本](server)、[校验清单](server/sha256.txt)和[数值复核工具](analysis)。[统计表](../../evidence/scale18)只收录已经核对的结果。

从仓库根目录运行 `python -B experiments/scale18/status.py` 可核对归档脚本摘要。完整的论文数值复核包见[项目首页](../../README.md)。归档脚本与当次运行的目录布局绑定，复算已发布数据请使用[数值复核工具](analysis/README.md)。

## 数据如何区分

| 一组数据 | 样本与用途 | 文件 |
|---|---|---|
| 旧流程 | `talk` 为汇报的 300 条，取自 `base` 的 500 条。按不同门槛复核同一批图 | [门槛计数](../../evidence/scale18/points.csv) |
| 底层替换 | `base` 和独立新增的 `fresh` 各 500 条。`lite_gspp`、`lite_prc` 只换 Ours 的符号层 | [分组计数](../../evidence/scale18/carrier.csv) · [分条件计数](../../evidence/scale18/carrier_by_query.csv) · [配对统计](../../evidence/scale18/carrier_inference.csv) |
| 验图端消融 | 签发图不变，只去掉一个读出分量。与重新签发的消融分开 | [分量结果](../../evidence/scale18/feature_ablation.csv) |
| 同批 200 条 | 从 `base` 的 25 个分组各取前 8 条，COCO 与 SDP 各 100 条。与汇报的 300 条重合 132 条 | [原图与历史改写图换门槛](../../evidence/scale18/paper_prior_same_sources.csv) · [复测设置](../../evidence/scale18/paper_settings.json) |

`paper_prior_same_sources.csv` 中 `at_report` 与 `at_paper` 在相同历史像素上计数。完整复测需要各方法独立重新签发。不能将旧图换门槛的结果当作完整复测结果，也不能将这 200 条重复加入新来源总数。

### 复测分母

完整的 200 来源复测包含 Lite、Tripwire、SemBind 各 600 条观测和 SEAL 的 800 条观测，共 2,600 条。`native_evidence.py` 的 `full` 入口负责检查和导出。`native_secondary.py` 另含图文相似度和同图反演对照。W 为通过，F 为明确判伪，U 为证据不足，N 为未检出。SemBind 与 SEAL 只输出 W 或 N。

### 论文对照范围

- [Tripwire 表 7](https://arxiv.org/pdf/2611.25226v1#page=28) 对应 GS++ 与 DINOv2 + SemBind128 单编码器。该算法按论文重建。三编码器主模型属于不同配置。
- [SemBind 表 4 至表 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/zhang26hj/zhang26hj.pdf#page=7) 对应 GS++-S。采用作者发布的语义掩码器和反演代码，按论文重建载体。两种方法的改写目标使用同一组经筛选的 I2P 提示词，样本和随机种子与作者有差异。
- [SEAL 表 2](https://openaccess.thecvf.com/content/ICCV2025/papers/Arabi_SEAL_Semantic_Aware_Image_Watermarking_ICCV_2025_paper.pdf#page=8) 报告 AUC。[作者脚本](https://github.com/Kasraarabi/SEAL/blob/92d31b31b93a6e373fe88a584c640beafb68c6fa/regeneration.py) 仅计算块距离。按匹配块数排序的 AUC 只作近似参照，达到 12 块的通过率另列。
