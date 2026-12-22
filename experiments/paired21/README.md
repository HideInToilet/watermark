# 1,000 个独立来源的配对评测

[结果与限制](../../docs/paired21.md) · [逐图记录](../../evidence/paired21/blind.csv.gz) · [复核程序](audit_panel.py)

本轮对照 PilotBind Lite 和 Tripwire-WM 的单编码器 GS++ 重建配置。每个来源各签发一张图，并生成一张未签发图。两种签发程序共用提示词、公开抽样种子、编号和改写目标，使用各自的密钥域与随机映射。每个来源分配到同一张卡完成两种签发。验证接口接收查询图、反演和声明的签发方密钥。原提示词与预期编号只用于生成、记账及事后核查。

## 取样和锁定

[取样脚本](server/sample_pair.py)从 COCO train2017 和 SDP train 各取 500 条提示，交替排列。每个来源另配一条 COCO train2017 改写目标。排除历史提示、旧改写目标、质量测量面板和存档 Imprint 文本。去重检查包括原始散列、规范化文本和两套 CLIP 分词后的序列。保留原有长度与内容筛选，因此结论仅针对筛选后的场景提示。50 个密钥组各含 20 个来源。两张卡按组交替分工，批量为 4，三个出图方法按批次轮换顺序。

[签发配置](../../evidence/paired21/allocation.json)、[读出配置](../../evidence/paired21/reader.json)与[阈值](../../evidence/paired21/scalar_thresholds.json)共同确定评测。统一读出采用 50 步空提示 DDIM 和旧面板选择的各自阈值。Lite 关闭监督分类，分数至少为 0.4493044012080172 才通过。Tripwire 单编码器要求分数至少为 −29.48525823257476。读不出编号或缺分均不通过。既有工作点独立统计，Lite 使用已有 20 步校准，Tripwire 使用已有 50 步工作点。两个工作点都从 VAE 后验均值开始。论文额外的解码器拟合开销与完整三编码器配置均未包含在内。

- 主结果要求一张图在原图、JPEG 70、模糊、加噪、中值滤波、缩放六项都通过，同时在 SD 2.1、SD 1.5 两套 Reprompt 上都未通过。两种模型都分别负责自身的反演和再生成。每个来源只计一次，任一环节失败都留在分母。
- 次要检验包括既有工作点联合成功率、统一读出正常通过率、统一读出改写通过率，三者作 Holm 校正。改写通过率越低越好。改写图的通过率以全部尝试为分母，文本对齐分数用于辅助判断改写完成情况。
- 严格追溯要求八次均正确读出编号。统一读出还要求改写分数有效且低于阈值，既有工作点要求两次都明确报伪。另列无签发生成图、错密钥和自然图的通过数。错密钥复用原图与反演，改为下一组的密钥，末组回到首组。
- 统计以配对密钥组为单位，整组重抽 50,000 次取差值的百分位区间。检验在组间独立、零假设下组差符号可交换的条件下，用整数动态规划计算所有符号组合的双侧尾概率，含等值情形。两个提示来源的分层计数仅作描述。

令 $B$ 表示六项正常图全部通过，$R$ 表示两次改写均未通过。每个指标在单个来源取 0 或 1。联合差值可按下面的恒等式分配给两部分。两条路径权重相同，结果只描述共现结构，不能推断因果。

$$
B_L R_L-B_T R_T =
\tfrac12(B_L-B_T)(R_L+R_T)+\tfrac12(R_L-R_T)(B_L+B_T).
$$

## 质量与迁移

[图像质量](../../evidence/paired21/quality_protocol.json)使用相同样本数的 Inception FID、无偏核估计 KID 和 ViT-g/14 原始图文余弦。COCO test2017 照片按固定优先级抽取，与另一项 GenEval 试验的自然图分开。照片和提示不一一匹配。FID 受样本数和域差异影响，尤其是 SDP 子集，不与更大规模的旧面板混排。生成图同时与同提示词的未签发分布比较。ViT-L/14 另测改写前后的来源提示、目标提示与签发图相似度。

[Imprint-F](../../evidence/paired21/impact_protocol.json)使用 [CVPR 2025 作者实现](https://github.com/and-mill/semantic-forgery/tree/ca68950cd7b53b8438a49580f134b2a0db28d778)与[已有适配器](../budget/imprint.py)。按固定顺序取 24 个不同密钥组，各抽一个来源，COCO 和 SDP 各 12 张。两种签发方法使用同一目标照片，每次只提供公开的签发 RGB 和目标 RGB。沿用作者脚本默认的 151 次更新，仅对终点图像计分，报告 PSNR 和 SSIM。生成与验收分进程执行，使用同一服务器账号，未建立操作系统级隔离。样本量较小，尤其应避免从零次通过推断总体概率为零。

## 复算与重跑

公开统计入口为 `python -B -m experiments.paired21.paired_analysis`，读取 `evidence/paired21/blind.csv.gz`。每行含方法、来源位置、查询名、RGB 散列、两个工作点的编号状态、既有判定和统一分数。所有原始图片、反演、私有面板与模型只保留在实验主机。完整重跑需要原始语料、历史排除清单、校准记录和已就绪的模型。

在获授权的 Linux 实验机设置独立的 `ROOT`，模型路径沿用 [预算实验](../budget/README.md)，启用离线模式。使用 `git archive 142f67cac8db1b0ed24f6059852da5cfc1628e0c experiments pilotbind evidence/budget requirements evidence/frontier` 生成 `$ROOT/lite.tar` 并解包到 `$ROOT/lite`，保持归档字节不变。将本目录、`server` 和 `$ROOT/lite` 加入 Python 搜索路径，后者优先。复制阈值到 `$ROOT/scalar_thresholds.json`。设置 `PAIR_PHOTOS` 指向 COCO test2017 JPEG 目录，将匹配版本的作者源码放在 `$ROOT/public_cvpr25`。

1. 设置 `PILOTBIND_SCALE18` 为包含历史私有面板和排除数据的目录。将 `sample_pair.py` 的压缩标准输出保存到 `$ROOT/inputs/sealed.json.gz`。核对清单摘要，再调用 `pair_issue.setup()` 和 `pair_read.prepare()`。
2. 设置 `CARD` 为获授权的物理卡编号 4 或 5，`CUDA_VISIBLE_DEVICES` 只填对应空闲卡的 UUID。两张卡分别依次运行 `pair_issue.py` 和 `pair_read.py`。执行 `pair_quality.py setup` 和 `impact_bank.py --seal` 后，`extra_reads.py natural` 读取配对的自然对照。各分片按输入散列恢复。
3. `pair_quality.py` 的 `real`、`signed`、`clip` 分别缓存自然图特征、生成图特征和图文余弦。`--cpu` 仅用于 GPU 可见列表为空的远程 CPU 进程。`report` 计算汇总。两种已发布改写与原图的对齐分数用 `pair_alignment.py` 计算。
4. `impact_bank.py` 只导出公开像素对。两张卡分别运行 `published_impact.py`，完成后用 `extra_reads.py impact` 读取结果。用 `export_paired.py panel` 和 `export_paired.py impact` 校对私有记录与公开像素散列，导出匿名统计输入。

## 数值复核

在仓库根目录运行 `python -B -m experiments.paired21.audit_panel`，重算联合指标、缺分上限、Imprint-F 判定、图文余弦变化与配对改写条件。程序与各汇总逐项核对。FID 和 KID 由服务器上的 Inception 特征计算，仓库提供结果与计算实现。程序还核对各次读出与图文对齐输入的 RGB 散列。

[额外的反演检查](../../evidence/paired21/decoder_protocol.json)在读完主面板后单独设立，沿用相同 RGB、相同读出门限。每个密钥组选 1 个 COCO 和 1 个 SDP 来源，主组 100 个。第二组与主组互斥。Imprint 部分沿用原 24 对。仅完整批次进入汇总。使用本目录下的 `server/decoder_panel.py`，先 `--seal` 核对协议，再用 `primary`、`extension` 或 `impact` 指定组别。相应的 `--export` 参数检查所有观测和 RGB 散列。不同进程对同一批次持有互斥文件锁，适用于空闲且授权的单卡。
