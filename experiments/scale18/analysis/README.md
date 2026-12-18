# 数值复核

使用 Python 3.10 及以上版本和 NumPy。工作目录为本目录。程序只读取脱敏统计文件，写入本目录的 `tables/`。无需 GPU 或模型。请保留 Python 断言检查。

## 已归档的结果

交接压缩包的本目录含 `data/` 和 `sha256.txt`。Git 只跟踪[汇总表](../../../evidence/scale18)，以免逐图数据进入版本库。若使用服务器副本，输入来自 `runs/budget/scale18/csv/`，另取 `runs/budget/scale18/codec_control.json.gz`。只复制清单列出的文件。

~~~sh
python -B check_evidence.py preflight
python -B recount_scale.py core
python -B check_evidence.py carriers
python -B paper_recount.py sample history
~~~

前两项核对样本、门槛、符号层及来源统计。第三项核对编号与读出。最后一项只处理复测样本清单和历史图。已经归档的各表解释见[实验目录](../README.md)。

## 后续数据到齐后

| 数值检查 | 额外输入 | 主要输出 |
|---|---|---|
| `python -B paper_recount.py paper bridge` | `paper_cases.csv`、`paper_seal_patch.csv` | `paper_differences.csv`、`paper_seal_auc.csv`、`paper_shared_subset.csv` |
| `python -B paper_aux.py main` | 同上 | 配对差值、区间和分块门槛分析 |
| `python -B recount_scale.py readers` | `sem_decoder.csv`、`tw_native_reader.csv` | `reader_sensitivity.csv` |
| `python -B paper_aux.py clip` | `paper_cases.csv`、`paper_clip.csv` | 图文相似度与误放计数 |
| `python -B recount_scale.py fair` | `fair_cases.csv`、`fair_controls.csv` | 旧流程的两组 500 来源对比 |
| `python -B paper_edits.py` | `paper_cases.csv`、`paper_edits.csv` | 五项正常变换，以及含亮度乘 1 的六项结果 |
| `python -B paper_aux.py article` | `paper_cases.csv`、`imprint_article.csv` | 20 对样本在 50、100、150 步的判定 |

表中命令只做数值分析。部分额外输入依赖独立导出或尚未启动的实验，当前主队列不会全部生成。不要把缺失条件记成零，也不要混用同一来源在不同流程中的结果。
