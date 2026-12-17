# 黑盒语义水印的单图比较

[Yossef、Patashnik 和 Zamir 的预印本](https://arxiv.org/html/2611.23208v1)从同一提示词的多个无水印候选中选择一张发布。[作者公开实现](https://github.com/avivyossef/distortion-free-semantic-watermark/tree/fce48bbcfa2c3b44d6170a695fe04dbbf4dacc08)包含编码器、候选选择与边界检测。该方法只需生成器提供样本。这里保留单图检验，评估共同的滤波和基本 Reprompt 条件。论文研究的集合检测、分布保证和生成多样性属于另外的问题。

| 标识 | 每条提示的候选数 N | 语义位数 M | 校准目标激活率 | 汉明半径 |
|---|---:|---:|---:|---:|
| `semantic8` | 8 | 4 | 10% | 1 |
| `semantic16` | 16 | 8 | 50% | 1 |
| `semantic32` | 32 | 12 | 75% | 1 |

## 生成、选择与检测

按[作者配置](https://github.com/avivyossef/distortion-free-semantic-watermark/blob/fce48bbcfa2c3b44d6170a695fe04dbbf4dacc08/configs/detection.yaml)选择三组参数，集合大小 B 固定为 1。以公共种子生成第一个候选，其他候选由清单种子和位置确定。相同提示下三组使用同一无水印序列的前 N 张，计费都包含相应的 N 次采样。图像编码器逐批提取 256 维单位向量。三组固定使用公开的第一组超平面，种子 2026090200。选取前 M 个单位高斯法向量，以点积非负记 1。

[区域分数](https://github.com/avivyossef/distortion-free-semantic-watermark/blob/fce48bbcfa2c3b44d6170a695fe04dbbf4dacc08/watermark/prf.py)使用密钥、码长及打包的区域码计算 HMAC-SHA256，取首 53 位的均匀区间中点。设同一区域有 m 张候选，区域分数为 u。选择 log(u)/m 最大的区域，再在该区域内均匀抽一张。平局和区内抽样使用以公共种子分域派生的随机流，测试每个密钥块固定一个发行方。没有根据任何验证结果重抽。仅将选择结果交给统一的编辑和改写程序。

检测器只接收待验图片和密钥。单图得分取当前区域和所有允许的相邻区域的分数最大值。相邻区域仅允许翻转一个距超平面不超过 δ 的位。先用 80 张独立校准原图，以最小距离的第 8、40、60 个顺序统计量确定三种配置的 δ。再在独立 1,000 张校准负例上确定通过阈值。原文提供多个目标，本研究的原生目标采用其中最严格的 1%。按[作者规则](https://github.com/avivyossef/distortion-free-semantic-watermark/blob/fce48bbcfa2c3b44d6170a695fe04dbbf4dacc08/watermark/calibration.py)在观察到的分数中选不超过 10 次误报且通过最多的阈值。没有任何这样的观察分数时，保留全拒绝结果。共用上限下，取严格超过第六高负例分数的最小可表示双精度数，等于该阈值判通过。区域数很少时，某些密钥可能完全无法通过，故须查看逐密钥结果。

## 模型及复核

[PILOTBIND_SEMANTIC 的输入清单](environment.json)记录了所需的全部摘要。子目录 `base/` 对应 [DINOv2-Base](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415)，`encoder/` 中使用[作者第 19840 步检查点](https://huggingface.co/avivyossef/semantic-entropy-encoder/tree/84a901426f775e8f1f4e703b13b9caafde7ecde6)。载入前逐一校验文件，仅读取模型参数。第 8 至 11 层的查询和值投影增加秩为 8 的 LoRA，缩放系数 1。直接计算原有线性层与低秩分支之和。取最后一层的 CLS 向量，经 768→512→256 的 GELU 网络和二范数归一化得到特征。图像处理器来自同一骨干模型。

选择、哈希和邻域计算按公开算法独立实现。在相同随机流的数值复核中，三种配置的 4,368 个区域分数、300 次合成候选池选择、1,200 次邻域得分均与所列提交一致。单元测试保存了分数向量、边界和缓存检查。该核对不覆盖 GPU 上不同库版本的最后一位浮点差异。实验用独立校准集、一个固定超平面组和共同的密钥块，论文用五组平面、多把密钥和交叉拟合。比较结论仅针对以上配置。
