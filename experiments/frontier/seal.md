# SEAL 的共享后端复现

## 两个版本

[Arabi 等，ICCV 2025，算法 1–3](https://arxiv.org/pdf/2503.12172)以未加水印的预览图为起点。BLIP-2 为该图生成描述，微调后的 MPNet 将描述编码为向量。签发器用这个向量构造初始噪声，再以同一提示词生成签发图。检测时只对待检图重新生成描述和噪声，比较它与该图的反演终点。两个版本均只输出通过（W）或未检出（N），无编号恢复或通用明确判伪输出。局部篡改的空间检验不属于本实验。

| 标识 | 噪声采样 | 错密钥试验 |
|---|---|---|
| `seal` | 论文算法 2。每个发行方用 32 字节盐值为投影与分块采样派生随机流 | 更换盐值后重建参考噪声 |
| `seal42` | [作者实验入口](https://github.com/Kasraarabi/SEAL/blob/92d31b31b93a6e373fe88a584c640beafb68c6fa/SEAL.py)使用固定种子 42，按[公开工具函数](https://github.com/Kasraarabi/SEAL/blob/92d31b31b93a6e373fe88a584c640beafb68c6fa/utils.py)的随机数顺序和哈希格式重建。供补充复核 | 不适用，所有调用共享同一个公开模式 |

每个初始噪声张量为 4×64×64，按空间顺序分为 32×32 个不重叠的 4×2×2 小块。每块用 7 条高斯随机超平面的符号产生采样种子。论文未约定整数序列化、哈希截断和高斯随机数实现。这里沿用研究中的以下实现约定，便于逐块复算。

- `seal` 采用从 1 开始的分块号和超平面号，均为四字节大端无符号整数。投影输入依次为 ASCII 字符串 `seal/projection`、零字节、分块号、超平面号和盐值。噪声输入依次为 `seal/noise`、零字节、分块号、7 个取值为 0 或 1 的字节和盐值。取 SHA-256 摘要前 8 字节作大端整数，作为独立 PyTorch 生成器的种子。该试验的盐值可由清单重建，仅供研究。
- `seal42` 的超平面使用连续的高斯抽样。每块按从 0 开始的分块号和位号构造 Python 浮点元组，第 j 位为 `10000.0 * i + j + bit[j]`。对该元组的字符串计算 SHA-256，取末四字节作大端整数。公开实现最后一次设置 CUDA 种子时加 4，于是投影流使用 46，分块流使用相应整数加 4。两种采样器都使用私有随机数生成器，避免改变其他方法的随机状态。

## 判定与校准

[ICCV 补充材料 §9.1](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Arabi_SEAL_Semantic_Aware_ICCV_2025_supplemental.pdf)规定每块的欧氏距离严格小于 2.3 才算匹配，至少 12 个匹配块才通过。对同一查询保存匹配总数，分别按原生门槛和统一误报上限判定。保持距离阈值不变，在 1,000 个校准负例中取第六高匹配数加 1，同分不拆开。若超过 1,024，则报告没有可行的计数门槛。原生门槛的实际误报率必须另用独立负例测定。原文的 AUC 不能换算成特定门槛下的误报保证。

统一实验采用[协议](protocol.md)中规定的 50 步一阶 DPM-Solver、8 位 RGB 交接和空提示词反演。预览图由公共随机种子和 `controls.unmarked` 产生。每张图独立生成描述，检测只使用该图的第 50 步反演终点。两个版本的结果都应标明采用共享扩散后端。

## 离线运行与复核

- `PILOTBIND_SEAL_BLIP2` 指向 [Salesforce/blip2-flan-t5-xl 固定版本](https://huggingface.co/Salesforce/blip2-flan-t5-xl/tree/0eb0d3b46c14c1f8c7680bca2693baafdb90bb28)。使用原生处理器和默认生成配置，以半精度加载。
- `PILOTBIND_SEAL_EMBED` 指向 [kasraarabi/finetuned-caption-embedding 固定版本](https://huggingface.co/kasraarabi/finetuned-caption-embedding/tree/1f155d6a17f7a176d7d269f7ec04bcfa376ce297)。保留 `modules.json`、`sentence_bert_config.json` 和 `1_Pooling/config.json`。按[模型卡](https://huggingface.co/kasraarabi/finetuned-caption-embedding)在单精度 MPNet 末层做掩码均值池化，输出 768 维单位向量。最大长度为 512 个词元。
- 运行时采用仓库的远端离线 GPU 依赖，模型文件使用 Safetensors。该适配器无需 DINOv2。模型及作者仓库代码均不随本仓库分发。作者代码仓库与微调文本编码器模型卡未列出明确的再分发许可。
- 运行 `python -m unittest tests.test_frontier_seal -v` 可检查判定边界、同分处理和验证器输入。环境含 PyTorch 时，还会用 CPU 合成向量检查分块布局、私有随机流、错密钥和距离计算。CPU 合成测试不检验模型推理或 GPU 上的逐像素复现。
