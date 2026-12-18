# PilotBind 盲验水印

`watermark` 是论文主方法的独立仓库。签发器给 SD 2.1 生成的图片写入编号与内容特征。验证器只需要**待检图和签发方密钥**，可以在缺少生成提示词、签发草图和预期编号的情况下验证。

**PilotBind Lite 实验交接**　[检查运行状态与日志](experiments/scale18/README.md) · [已核对的统计表](evidence/scale18) · [原有评测协议](experiments/budget/README.md)

## 主方法 PilotBind v2

新图使用 [PilotBind v2](pilotbind/recovery/verified.py) 签发。每张图用同一个编号和同一帧做一次草图、四次内容更新，共生成五次。读取时从同一条反演轨迹恢复编号，再用分频带的导频估计核验 SSCD、DINOv2 全局与局部特征、低频亮度。只有返回 `Watermarked` 时，`authenticated_index` 才是通过认证的编号。

| 使用场景 | 独立入口 |
|---|---|
| 查看 v2 配置，无需加载模型 | `python -m pilotbind.recovery info` |
| 新图签发与验证 | `python -m pilotbind.recovery issue` 与 `verify` |
| 读取已签发的 v1 图片 | `python -m pilotbind.recovery verify-v1`，沿用原签发密钥与 v1 内容阈值 |
| 复现 v1 原始结果 | `python -m pilotbind` 与[原始参数](pilotbind/policy.json) |

[滤波与编号恢复](docs/recovery.md) · [独立比较协议](experiments/frontier/protocol.md) · [开发数据复核表](evidence/frontier/development.csv)

在参与开发的 96 个来源上，用 v2 重新签发后，高斯模糊和中值滤波各有 96/96 通过。已签发的 v1 图片经兼容入口读取时，两项分别有 85/96 与 90/96 通过。开发结果用于检验机制。正式比较先在 500 个新来源上评测 7 个 GS++ 配置，再用同样的 500 个来源比较独立签发的完整版、两次生成对照和 SEAL。全部 38 个配置共用前 200 个来源。参见[样本与统计方法](experiments/frontier/design.md)和[执行与核验](experiments/frontier/batch.md)。

## v1 独立验证

| 验证问题 | 结果 |
|---|---|
| 新签发的原图有多少通过 | 31/32（96.9%） |
| 正常编辑后有多少通过 | 242/288（84.0%） |
| 正常原图和编辑有多少被明确误判为伪造 | 0/320 |
| 改写后仍有多少通过 | 2/192（1.04%），来自同一张原图 |
| 有多少原图至少一次改写被放行 | 1/32 |
| 无关自然照片有多少通过 | 0/900 |

改写实验按已发表的基本 Reprompt 流程进行。每个来源有 6 次改写。192 次改写中，151 次明确判为不符，3 次暂不确认，36 次未检出，2 次误放。四时间点检查额外拦下 1 次改写，也额外拒绝 2 次正常编辑。只看终点可以拦下同一次改写。正交残差和两种二阶统计量没有减少这批漏检。

[独立验证与漏检案例](docs/evaluation.md) · [论文图表](figures) · [复现实验](docs/reproduction.md)

![左上比较正常编辑通过数，右上统计受影响的来源，下方列出所选方法在独立样本上的全部判决。](figures/decisions.png)

## 怎么读判定

| 返回值 | 含义 | 使用方式 |
|---|---|---|
| `Watermarked` (W) | 编号、内容与一致性检查均通过 | 唯一的通过结果 |
| `Forged` (F) | 导频或内容与签发证据显著不符 | 记录明确冲突，不能由此推断行为人的意图 |
| `Unverified` (U) | 证据不足，或一致性检查未通过 | 暂不确认 |
| `Unwatermarked` (N) | 未检出当前密钥的签发符号 | 无法确认该密钥的水印 |

仅恢复出编号不足以通过验证。论文中分别统计“改写图被放行”和“未能明确判伪”，也分别报告正常图被误判和无法确认的数量。

## v1 选型依据

在[64 个来源的配对比较](docs/selection.md)中，四套配置只有它同时达到预定的原图通过、编辑通过和误报要求。它通过 62/64 张原图和 495/576 次正常编辑。384 次 Reprompt 中有 3 次被放行。选型结束后，固定签发方式、全部阈值与模型，另用 8 把新密钥、32 个新来源及 96 条替换提示词进行上面的独立验证。

## v1 方法

1. **签发。** 在正交 DCT 坐标中用符号承载随机编码的编号与归属信息。用同一编号的导频生成草图，把四项内容特征分频带写入幅值，再用同一提示词生成签发图。
2. **盲解。** 用空提示词反演，从终点恢复编号与符号，用密钥重建导频和盲解模板。计算内容相似度及计入共享增益误差的标准误。
3. **验证。** 先检查导频和内容，再比较净化前后的特征以及四个反演时间点的通道变化。正交残差、二阶统计量和随机投影作为机制对照单独报告。

[理论推导](docs/theory.md) · [盲解模板的误差](docs/template.md) · [首轮机制实验](docs/pilot.md) · [配对选型与漏检分析](docs/selection.md) · [研究来源](docs/provenance.md) · [参考文献](docs/references.bib)

## 复核与使用

在仓库根目录、Python 3.10 环境中运行下列命令即可检查论文数据。数值复核不加载模型。

~~~sh
python -m pip install -r requirements/cpu.txt
python -m pilotbind.recovery info
python -m unittest discover -s tests -q
python -m experiments.audit
python -m experiments.frontier.development evidence/frontier
~~~

图像签发和盲验仅在已配置离线资产的远程 Linux GPU 上运行。先按[复现指南](docs/reproduction.md)配置运行环境。新建私有密钥库后，后续签发沿用同一个库，避免复用编号。

~~~sh
python -m pilotbind.recovery keygen --key private/issuer.sqlite
python -m pilotbind.recovery issue --key private/issuer.sqlite --prompt "A blue ceramic bowl beside a window." --out runs/release.png
python -m pilotbind.recovery verify --key private/issuer.sqlite --image runs/release.png
~~~

安装包只包含主方法和校准参数。实验使用可复现的公开随机流，不能用于真实签发。仓库保留观测记录、程序与数据指纹，不分发模型权重、数据集原图或签发密钥。结果限于所测系统和已发表的基本 Reprompt 流程，无法证明面向任意伪造方式的安全性。
