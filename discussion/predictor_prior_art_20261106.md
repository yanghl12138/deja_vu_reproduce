# Predictor 改良的已有工作核对（2026-11-06）

## 结论

**按神经元重要性加权 BCE、用 top-k 集合作为预测标签、预测连续重要性后按预算截断，都已有相关尝试。此次定向检索尚未找到与本项目“signed pre-ReLU top-k 标签 + post-ReLU importance 加权 BCE”完全一致的方案。** 未找到不等于不存在，也不能只凭具体公式不同就认定有充分创新性。

本轮只读核对已有实验与论文/作者代码，不启动训练或评估。项目的实测改善应解释为相对本地 nonzero 复现基线的质量改善，不是已证明超过 DejaVu 论文系统，也不是实测稀疏内核加速。

## 1. 本次实际核对的最新改良

并非只看旧讨论顶部的125M四档实验，还核对了11月5日350M/1.3B和11月6日6.7B的三方法、20档epoch网格。

- nonzero：`y_j = 1[ReLU(z_j)>0]`，类别加权 BCE。
- pre-ReLU top-k：`y_j = 1[j ∈ stableTopK(z,K)]`，按带符号值降序，不取绝对值；完全相同值按神经元索引处理。仍使用类别加权 BCE。
- pre-ReLU top-k + importance：标签不变，以原 post-ReLU 非负激活 `a` 加权逐元素 BCE；`m=mean(topK(a))`，`w_j=min(10,1+a_j/max(m,1e-8))`，`L=sum(w*BCE_pos)/sum(w)`。

实现：[signed 标签](<../experiments/predictor/dataset.py#L116-L127>)、[损失及权重](<../experiments/predictor/train_predictor.py#L189-L215>)。结构仍为两层无bias线性分解，不是新引入非线性：[predictor](<../experiments/predictor/models.py#L7-L21>)。

### 同模型、同100 epochs预算下的结果

评估为WikiText validation 64×256、FP16、MLP keep=.1、attention dense；seed0、rank1000，每层按recall@K选best≤预算，不是统一last。训练使用WikiText train64×256、内部sequence划分留5%验证；350M/1.3B/6.7B三方法使用同一模型的相同训练设置。125M的100轮评估为历史产物复用。

| 模型/原始结果 | nonzero ΔNLL | pre-ReLU top-k ΔNLL | 再加importance ΔNLL |
| --- | ---: | ---: | ---: |
| [125M](<../outputs/predictor_epoch_grid_20261105/eval/comparison.csv#L59-L61>) | 0.256672 | 0.266348 | 0.239610 |
| [350M](<../outputs/scale_epoch_grid_20261105/eval/opt-350m/comparison.csv#L59-L61>) | 0.139991 | 0.135649 | 0.140694 |
| [1.3B](<../outputs/scale_epoch_grid_20261105/eval/opt-1.3b/comparison.csv#L59-L61>) | 0.744525 | 0.197853 | 0.184696 |
| [6.7B](<../outputs/scale_epoch_grid_opt67b_20261106/eval/opt-6.7b/comparison.csv#L59-L61>) | 0.457079 | 0.145645 | 0.126704 |

1.3B与6.7B的改善确实明显，且大部分改善在未加importance的pre-ReLU top-k组已经出现；importance进一步带来较小增益。不能概括为四模型都明显改善，350M加权组在100轮略差于nonzero。1.3B加权组PPL比从2.105442降为1.202853，6.7B从1.579453降为1.135081；仍非无损。

配置与来源：[350M/1.3B配置](<../outputs/scale_epoch_grid_20261105/config.json>)、[训练脚本](<../outputs/scale_epoch_grid_20261105/run_train_350m.sh#L27-L44>)；[6.7B配置](<../outputs/scale_epoch_grid_opt67b_20261106/config.json>)、[训练脚本](<../outputs/scale_epoch_grid_opt67b_20261106/run_train.sh#L8-L26>)、[60项评估完成检查](<../outputs/scale_epoch_grid_opt67b_20261106/final_validation.json>)。数据来源：[1.3B train metadata](<../outputs/predictor_data/opt-1.3b/wikitext_train/metadata.json>)、[6.7B train metadata](<../outputs/predictor_data/opt-6.7b/wikitext_train/metadata.json>)。

边界：单种子探索性结果，验证集已有历史观察；nonzero→pre-ReLU top-k同时改变固定K成员资格、类别权重等。**已有post-ReLU top-k历史对照，不应称为从未做过**；尚不齐全的是与最新网格完全统一选模等条件的对照，不能把全部差值归因于“零激活补位改为负值排序”。本次未重建所有checkpoint内容哈希或重跑结果，也不将这批网格混入另一套冻结factorial协议。

### 补充：用户指出的既有post-ReLU对照

用户提醒此前缺少ReLU非激活区间数值信息的方案差于基线。本次重新核对：OPT-125M/WikiText/keep=.1，5 epochs的nonzero ΔNLL=2.918498，post-ReLU top-k=4.623100；只给post-ReLU激活加importance后为3.148943，仍差于该5轮基线，见[原始短训对照](<../outputs/predictor_eval_mlp_topk/opt-125m_topk_loss_compare.csv#L2-L3>)与[importance结果](<../outputs/predictor_eval_mlp_importance_weighted/opt-125m_importance_weighted_long_epochs_compare.csv#L2>)。100 epochs时，post-ReLU top-k+importance为0.600168，仍差于nonzero的0.256672；signed pre-ReLU top-k+importance为0.239610，见[旧100轮结果](<../outputs/predictor_eval_mlp_importance_weighted/opt-125m_importance_weighted_long_epochs_compare.csv#L5>)与[新100轮三组结果](<../outputs/pre_relu_topk_importance_20261105/comparison.csv#L11-L13>)。这不表示所有epoch下post-ReLU加权都比nonzero差。

因此，已有证据不只是“加importance后变好”，还包含“仅利用ReLU后信息的top-k方案不足”的历史对照。需要优先关注的具体差异是**被ReLU截断的负值大小/排序如何进入监督**。严格说，本项目将其用于构造signed top-k标签；额外importance仍来自post-ReLU，非激活项的该importance乘数为1，并非新增了按负值大小变化的BCE权重。旧post-ReLU加权100轮按coverage_recall选模，新pre-ReLU组按recall@K选模，见[旧训练配置](<../scripts/predictor_train_125m_mlp_importance_weighted_epochs100.sh#L15-L18>)；所以已有历史证据与完全受控的机制归因应区分，不应据此忽略已有实验或直接要求从头重复。

## 2. 最直接的相关工作

### A. Fast Forward：importance-weighted BCE 的直接先例

- **题名**：Fast Forward: Accelerating LLM Prefill with Predictive FFN Sparsity。
- **作者/年份**：Aayush Gautam、Mukul Gagrani、Junyoung Park、Mingu Lee、Chiris Lott、Narasimha Reddy，2026（作者名按arXiv记录；HTML正文拼作Chris Lott）。
- **发表信息**：本次核对为arXiv预印本，2026-01-30提交，arXiv:2602.00397；未核实正式录用信息，不因使用ICML模板就标为ICML论文。
- **原文证据**：[§3.2 Training / Eq.(19)](https://arxiv.org/html/2602.00397v1#S3.SS2.SSS0.Px3)：按dense FFN激活范数构造top50%正标签；正例按排名区段赋32、16等指数递减权重，负例权重1，再训练weighted BCE。
- **重合**：明确已有“较重要神经元的预测错误应承受更大BCE代价”的同领域方法，不宜将这一总想法作为首次提出。
- **不同**：该方法针对128-token block聚合专家预测，含attention pooling、误差补偿与分层预算；本项目是逐token预测，使用连续归一化激活权重、截断10并保留pos_weight，且标签来自signed pre-ReLU而非激活范数。
- **访问**：[元数据](https://arxiv.org/abs/2602.00397)、[PDF入口](https://arxiv.org/pdf/2602.00397)。所查论文与作者页未定位到官方代码链接；引用次数未查询。

### B. DIP论文的predictive GLU基线：top-k标签+BCE已有代码

- **题名**：Efficient LLM Inference using Dynamic Input Pruning and Cache-Aware Masking。
- **作者/年份**：Marco Federici、Davide Belli、Mart van Baalen、Amir Jalalirad、Andrii Skliar、Bence Major、Markus Nagel、Paul Whatmough；预印本2024，MLSys 2025；arXiv:2412.01380。
- **证据**：[作者仓库README](https://github.com/Qualcomm-AI-research/dynamic-sparsity)区分predictor基线与predictor-free的DIP主方法；[loss实现](https://github.com/Qualcomm-AI-research/dynamic-sparsity/blob/main/contextual_sparsity/masking_hooks/trained/loss.py)中`build_abstopk_cross_entropy_loss`将`Abs → TopKMask`所得二值标签送入Bernoulli BCE，默认target为完整激活`act`（GLU输出）；[loss配置](https://github.com/Qualcomm-AI-research/dynamic-sparsity/blob/main/scripts/config/predictor/loss/abstopk_ce.yaml)为keep=.1。
- **重合**：神经元top-k集合监督+BCE是明确先例。
- **不同**：绝对值post-GLU top-k，不是signed pre-ReLU top-k；该loss未见连续magnitude加权。不能误写成DIP主方法本身训练了这样的predictor。
- **访问**：[正式PDF入口](https://proceedings.mlsys.org/paper_files/paper/2025/file/afd6374c7f2839cba22f537f15f4f760-Paper-Conference.pdf)、[arXiv](https://arxiv.org/abs/2412.01380)、[官方代码](https://github.com/Qualcomm-AI-research/dynamic-sparsity)。引用次数未查询；代码核对为2026-11-06所见main，非固定提交快照。

### C. ShadowLLM：连续重要性预测与排序/预算截断的先例

- **题名**：ShadowLLM: Predictor-based Contextual Sparsity for Large Language Models。
- **作者/年份**：Yash Akhauri、Ahmed F. AbouElhamayed、Jordan Dotzel、Zhiru Zhang、Alexander M. Rush、Safeen Huda、Mohamed S. Abdelfattah，EMNLP 2024。
- **标识**：arXiv:2406.16635；DOI:10.18653/v1/2024.emnlp-main.1068。
- **原文证据**：[§3–4](https://arxiv.org/html/2406.16635v2#S4)使用梯度相关plainact重要性、预测相对重要性并进行local/global pruning、随稀疏率变化评估；[Appendix A.1 Table3](https://arxiv.org/html/2406.16635v2#A1.SS1)明确Criterion为**MSELoss**。
- **重合**：学习连续神经元重要性、用分数排序而非仅判断是否nonzero，以及统一预测器支持预算选择，这个大方向不是空白。
- **不同**：使用首层attention输出预测全模型的重要性，训练为MSE回归，不是importance-weighted BCE，也不是本项目讨论的差距加权pairwise logistic。不要把其“ranking”措辞误读为使用了pairwise ranking loss。
- **访问**：[官方元数据](https://aclanthology.org/2024.emnlp-main.1068/)、[PDF入口](https://aclanthology.org/2024.emnlp-main.1068.pdf)、[官方代码](https://github.com/abdelfattah-lab/shadow_llm/)。引用次数未查询。

### D. LLM in a Flash：近零preactivation的邻近证据，但不是同一标签方案

- **题名**：LLM in a flash: Efficient Large Language Model Inference with Limited Memory。
- **作者/年份**：Keivan Alizadeh、Iman Mirzadeh、Dmitry Belenko、Karen Khatamifard、Minsik Cho、Carlo C Del Mundo、Mohammad Rastegari、Mehrdad Farajtabar；预印本2023，ACL 2024；arXiv:2312.11514。
- **原文证据**：[§3.1与Fig.3](https://arxiv.org/html/2312.11514v3#S3.SS1)：低秩预测器区分ReLU是否为零，训练使用balanced positive/negative loss；图中分析preactivation分布与接近0的false positives。原文这一段未给精确loss公式。
- **重合与不同**：考虑激活阈值附近的预测误差很相关，但观察“误报接近0”不等于训练时用signed pre-ReLU top-k补足正标签；正负类平衡也不是连续激活重要性加权。
- **访问**：[元数据](https://arxiv.org/abs/2312.11514)、[PDF入口](https://arxiv.org/pdf/2312.11514)。所查arXiv页面未提供可核验官方代码链接；引用次数未查询。

## 3. 原始DejaVu中的“weighted”应如何区分

DejaVu本身并非完全未加权的BCE：[本地参考实现](<../reference/DejaVu/sparse_predictor/trainer_mlp.py#L86-L101>)先将数值转成`y>0`二值标签，再按batch正例比例平衡正负类；连续激活幅值已被丢弃。它与本项目再按`a_j`区分大小激活的importance权重不同。基线结构亦与[参考实现](<../reference/DejaVu/sparse_predictor/main_mlp.py#L150-L153>)一致为两层无bias线性。

论文：Zichang Liu等，Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time，ICML 2023，arXiv:2310.17157；[官方元数据/PDF入口](https://arxiv.org/abs/2310.17157)、[官方代码](https://github.com/FMInference/DejaVu)。引用次数未查询。

## 4. 可以保留的研究问题与最小对照建议

1. **先复用既有post-ReLU失败对照，聚焦signed pre-ReLU监督的独立贡献。** 不把已完成的post-ReLU top-k及importance长训练误报为不存在。若后续需要更严格机制归因，再仅补齐更新预算、输入、类别权重/选模等未对齐条件；关注正激活数不足K的token/层，而不是从头重复全部历史实验。
2. **把FastForward式rank分段权重列为文献对照。** 若比较本项目的连续权重，保持token粒度等其他因素不变，不把整个block-wise系统直接当单变量loss基线。
3. **若继续多预算排序方向，以ShadowLLM式连续回归为基线。** 需要比较同一个checkpoint的多个keep ratio、闭环ΔNLL与真实运行成本；输出可排序分数本身不足以构成新颖点。尚未授权或实施上述新增实验。

## 5. 检索范围与证据边界

- 检索日期：2026-11-06（Asia/Shanghai）。范围：DejaVu及后续2023–2026年LLM激活/上下文稀疏预测器，优先比较标签来源、loss、预测粒度、预算复用，而非罗列所有稀疏化论文。
- 代表实际查询：`LLM activation sparsity predictor "weighted" "loss"`；`sparsity predictor "importance" "binary cross"`；`"pre-activation" "predictor" "sparsity"`；`"Fast Forward" "Predictive FFN Sparsity"`；`LLM "predictor" "ranking loss" sparsity`；`"predictor" "pre-activation" "top-k" LLM`；`"pre-ReLU" "top-k" predictor`；`"dynamic input pruning" LLM Qualcomm`。
- 搜索索引用于发现，核心结论以上述官方全文HTML、正式元数据和作者代码为依据；未把聚合站/机器总结当方法证据。仅有标题/摘要或没有明确loss的候选不用于声称方案相同。
- 论文来源提供开放PDF入口，但本次未下载/验证PDF字节；FastForward、ShadowLLM与Flash核对了HTML方法正文，DIP核对了官方代码与仓库论文关联。没有检索引用次数，未知值不填0。
- 这是定向先例核对，不是穷尽式系统综述；“未发现完全相同方案”不构成首创、专利新颖性或可发表性保证。
