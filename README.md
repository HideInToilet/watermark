# PilotBind Lite 盲验水印

PilotBind Lite 把签发编号和四路图像特征写入 SD 2.1 生成的图片。验证时只需待检图片、签发方密钥和已部署的模型。验证器先恢复编号，再判断画面内容与签发时是否相符。只有 `Watermarked` 表示通过认证。

[论文 PDF](paper/PilotBind-Lite.pdf) · [LaTeX 源码](paper/PilotBind-Lite-source.zip) · [方法实现](pilotbind/lite/) · [签发与验证配置](pilotbind/lite/policy.json)

## 1,000 个新来源的配对实验

两种方法使用相同的提示词、抽样种子和编号，各自签发图片。一次联合成功要求同一来源的原图与五种常规处理全部通过，且两次 Reprompt 改写都被拒绝。统一使用 50 步反演后，Lite 比 Tripwire 单编码器多通过 **66 个来源**。按 50 个密钥组配对重抽，联合成功率差为 6.6 个百分点，95% 区间为 5.2 至 8.1 个百分点。

| 统一 50 步 | Lite | Tripwire 单编码器 |
|---|---:|---:|
| 正常图通过 /6,000 ↑ | 5,957 | 5,786 |
| 改写误放 /2,000 ↓ | 24 | 30 |
| 同一来源六项正常图全部通过 /1,000 ↑ | 986 | 922 |
| 联合成功 /1,000 ↑ | 970 | 904 |
| 联合成功且八次编号正确、两次改写都有有效分数 /1,000 ↑ | 947 | 764 |

差异主要来自正常图保留。改写误放率的差值区间包含零。对照采用 DINOv2-Giant 与 SemBind128 的单编码器重建，两方均从 VAE 后验均值开始，未评测默认三编码器配置或额外的 100 步 VAE 优化。

[配对结果与局限](docs/paired21.md) · [取样、阈值与协议](experiments/paired21/README.md) · [匿名观测](evidence/paired21/) · [单编码器对照范围](docs/tripwire_comparison.md)

## 离线复算

使用 Python 3.10，在仓库根目录运行。复算使用已归档的记录，无需模型、原图或 GPU。

```sh
python -m pip install -r requirements/cpu.txt
python -B -m experiments.paired21.audit_panel
python -B -m experiments.assessment
python -B -m unittest discover -s tests -q
```

`audit_panel` 复核 1,000 对新来源的统计量，`assessment` 复算[论文的 500 个来源及补充实验](docs/assessment.md)。论文面板中 Lite 联合成功 490/500，单编码器对照为 437/500。两个面板分别报告。

[下载论文离线复核包](https://raw.githubusercontent.com/HideInToilet/watermark/959e2d5cf44dea42775adad84a322de7c70ce8a0/evidence/assessment/pilotbind-audit.zip)（42.2 MiB）。解压后在包内运行 `python -B run_all.py`，可重建 210 张结果表和 12 张提示词专项表。论文源码包另含 `verify_bundle.py`，可校验文件摘要、证据索引和 LaTeX 表格。下载文件的 SHA-256 为 `964bab126f54a38aa770ba0fbd12d1720df1c40b8787a371839d96dfea035d87`。

## 方法与复现

- **Lite**　[命令行](pilotbind/lite/cli.py) · [扩样实验](experiments/scale18/) · [质量评估](experiments/visual_quality/) · [像素复位](docs/pixel_alignment.md)
- **早期方法**　[v1 校准](docs/pilot.md) · [选型](docs/selection.md) · [评测](docs/evaluation.md) · [理论](docs/theory.md) · [v2 恢复](docs/recovery.md)
- **复现资料**　[环境与操作](docs/reproduction.md) · [研究来源](docs/provenance.md) · [文献](docs/references.bib) · [实验记录](evidence/)

旧签发图须沿用对应版本的参数与密钥。生成与模型推理只在获准的远程环境运行。
