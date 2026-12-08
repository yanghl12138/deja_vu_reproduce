# DejaVu Predictor 复现实验结果

## 2026-11-06：跨模型epoch网格与已有工作核对

后续350M/1.3B及6.7B三方法网格已比下节125M实验更新：100 epochs预算下，1.3B的nonzero/pre-ReLU top-k/再加importance ΔNLL为0.744525/0.197853/0.184696，6.7B为0.457079/0.145645/0.126704；350M收益较小，importance并非普遍改善。最新配置、原始产物、单种子适用范围及FastForward/DIP/ShadowLLM/Flash的先例核对统一见[Predictor改良与已有工作](<predictor_prior_art_20261106.md>)。本次只读检查，不启动新实验。

## 2026-11-05：pre-ReLU top-k 加 importance（已完成）

用户要求其他配置相同，只增加importance加权。本轮复用下节已完成实验的原features、post-ReLU importance及精确对齐的signed preactivation缓存，不重新采集，不重训基线，不改变recall@K选模。

- 训练标签仍为signed pre-ReLU稳定top-k，K=307；加权来源是**原ReLU后非负importance**，不是signed值或其绝对值。
- 复用现有公式：`m_t=mean(topK(a_t))`，`w_tj=min(10,1+a_tj/max(m_t,1e-8))`，`L=sum(w*BCEWithLogits(s,y,pos_weight=p))/sum(w)`。保留原类别pos_weight（全缓存标签统计）和逐batch归一化；非正激活权重为1，全零token亦为1。
- 其余配置与下节相同：OPT-125M全部12层、原WikiText train64×256、sequence61/3、seed0、rank1000、batch512、AdamW lr1e-4/weight_decay0.01、keep=.1、attention dense、每epoch按原post-ReLU recall@K选best。每层从头训练100 epochs，在5/20/50/100保存best≤E和last@E，各档best闭环评估原WikiText validation64×256/FP16。
- 最小源码变化仅取消pre-ReLU标签对importance损失的组合禁用，既有损失函数、标签、采集、模型和推理不变。16项signed/采集/训练测试（含手算权重、负值补位、全零、CPU前缀及save不影响RNG）通过；真实GPU短测验证独立2 epochs与3 epochs的epoch2 best/last/history精确一致。
- [配置](<../outputs/pre_relu_topk_importance_20261105/config.json>)、[输入复用核验](<../outputs/pre_relu_topk_importance_20261105/input_verification.json>)、[启动脚本](<../outputs/pre_relu_topk_importance_20261105/run.sh>)；独立screen `pre_relu_topk_importance_20261105`于19:21:53开始、19:29:24结束，训练/保存/评估合计7分31秒（不含前置验证）。[运行日志](<../outputs/pre_relu_topk_importance_20261105/run.log>)exit=0，12/12层训练、48套层×预算best/last（96个checkpoint）及4/4闭环评估完成；dense/oracle参考与上一轮精确一致。cron已在退出后清理，没有重训基线。
- 主对照是上一轮未加权pre-ReLU组和历史nonzero组。历史post-ReLU top-k+importance采用coverage_recall选模，故只能作辅助参考，不将与其差值解释为纯标签效应。本轮维持单种子、已观察验证集的探索性结论范围。

### 加权实验结果（各预算的逐层best，非统一last）

来源：[三组对照JSON](<../outputs/pre_relu_topk_importance_20261105/comparison.json>)、[CSV](<../outputs/pre_relu_topk_importance_20261105/comparison.csv>)、[各层实际best epoch](<../outputs/pre_relu_topk_importance_20261105/checkpoint_epochs.json>)。

| epoch预算 | nonzero ΔNLL | pre-ReLU未加权 ΔNLL | pre-ReLU加权 ΔNLL |
| --- | ---: | ---: | ---: |
| 5 | 2.918498 | 4.759864 | 4.191980 |
| 20 | 3.531734 | 4.144330 | 2.122779 |
| 50 | 0.659619 | 0.822932 | 0.675871 |
| 100 | 0.256672 | 0.266348 | 0.239610 |

本轮importance加权在四档均降低pre-ReLU组的ΔNLL，差值分别为−0.567884、−2.021551、−0.147061、−0.026738。与nonzero相比，20/100 epochs更好，5/50 epochs仍更差，不概括为所有训练预算下都优于nonzero。

100 epochs的PPL比：nonzero=1.292621、未加权pre-ReLU=1.305189、加权pre-ReLU=1.270753；predictor coverage分别91.5811%、91.8784%、91.7763%。因此本轮加权组相对nonzero的端到端改善较小（ΔNLL低0.017062），且不是coverage最高的一组；仍需遵守单种子历史对照的适用范围，不宣称显著或普适改善。

## 2026-11-05：pre-ReLU top-k BCE 实施方案（已批准）

用户批准先测试 signed pre-ReLU top-k BCE，直接复用现有 nonzero 基线，并分别保留5、20、50、100 epochs结果；本轮不启动预算无关排序方案，也不改冻结 factorial 矩阵。

- 配置与[历史长训练配置](<../outputs/nonzero_long_epochs_20261105_1700/config.json>)一致：OPT-125M全部12层、原 WikiText train64×256缓存、sequence划分61/3、seed0、rank1000、batch512、AdamW lr1e-4/weight_decay0.01、keep=.1，attention dense。每epoch31次更新，四档分别155/620/1550/3100 updates。
- 唯一方法变化：以fc1的**带符号原始输出**构造K=307个正标签（值降序，完全相同按索引升序），仍为pos-weighted BCE，不加importance。新标签独立保存；原feature和ReLU后importance保持不变，不能将负激活当作coverage贡献。
- 维持旧训练规则：pos_weight按整个64条缓存计算（包含内部valid）；每epoch按原ReLU后oracle的recall@K选best，保留旧eval的torch.topk/ties及coverage聚合口径。该历史规则有局限，但本轮不混入额外方法变化。
- 每层训练一次100 epochs，在E=5/20/50/100分别保存last@E与best≤E；需验证与独立短跑的前缀一致。每档best全层闭环评估同一WikiText validation64×256、FP16，报告ΔNLL、PPL ratio、coverage，另保留last参数但不新增last评估。
- preactivation按原BF16采集路径补采，逐token复采feature/importance与旧FP16缓存精确比对后才允许训练。独立输出位置为`outputs/pre_relu_topk_20261105/`；[基线核验脚本](<../outputs/pre_relu_topk_20261105/audit_baseline.py>)记录四档可观察配置及当前文件哈希；旧summary没有当时checkpoint哈希，不将其描述为完整历史来源重建。
- 实施验证：14项新增CPU测试及8项既有回归通过；真实GPU短测中独立2 epochs与3 epochs的epoch2前缀history/权重精确一致，save不改变训练轨迹；全保留检查ΔNLL=0、logit MSE=0、top1 agreement=1。12层补采均通过历史feature/importance精确对齐；[标签诊断](<../outputs/pre_relu_topk_20261105/label_diagnostics.json>)区分正激活数量、负值补位和旧torch.topk平局差异。
- 已通过[运行脚本](<../outputs/pre_relu_topk_20261105/run.sh>)在screen `pre_relu_topk_20261105`完成；[运行日志](<../outputs/pre_relu_topk_20261105/run.log>)显示19:00:28开始、19:08:35结束（8分7秒，含剩余11层采集、诊断、训练和四档评估，不含先前首层采集/短测），exit=0。12/12层训练至100 epochs，48套层×预算best/last保存及4/4闭环评估完成；dense NLL与oracle ΔNLL均匹配历史参考。cron完成后清理，未重训nonzero。

### 本轮结果（单种子、历史基线对照）

来源：[完整对比JSON](<../outputs/pre_relu_topk_20261105/comparison.json>)、[CSV](<../outputs/pre_relu_topk_20261105/comparison.csv>)；每档用截至该训练预算的逐层best组合评估，不是统一last。

| epoch预算 | nonzero ΔNLL | pre-ReLU top-k ΔNLL | nonzero PPL比 | pre-ReLU top-k PPL比 |
| --- | ---: | ---: | ---: | ---: |
| 5 | 2.918498 | 4.759864 | 18.513456 | 116.730041 |
| 20 | 3.531734 | 4.144330 | 34.183183 | 63.075357 |
| 50 | 0.659619 | 0.822932 | 1.934056 | 2.277166 |
| 100 | 0.256672 | 0.266348 | 1.292621 | 1.305189 |

**本轮未观察到pre-ReLU top-k优于nonzero的端到端收益：四档ΔNLL均更高，100 epochs时接近但仍差0.009676。** 100 epochs的predictor coverage从0.915811升至0.918784，recall@K从0.520092升至0.521835，但闭环NLL未改善，不能用这点机制指标提升宣称更好。本对照不区分top-k本身与pre-ReLU来源的独立作用，也不能由单种子给出显著性结论。
- 本次批准仅允许必要的可选采集、标签和里程碑接口及测试，旧CLI默认行为不变，不改模型或第三方库。原始产物不覆盖。最终验证集已有历史观察，本轮是探索性历史对照；不能由A/B直接归因于pre-ReLU而非top-k本身，后者需另行授权post-ReLU top-k对照。

## 2026-11-05：预算无关的重要性排序（后续可选方案，待验证）

### 用户目标与方案状态

用户提出探索独立二分类 BCE 以外的监督，直接预测神经元重要性的大小关系；随后明确：**希望一个 predictor 输出统一顺序，在推理时支持多个保留预算，而不是每个预算单独训练。** 本节按用户要求记录讨论，作为后续可选方向；尚未确定损失、采样或实验配置，未实现、未启动新实验，也不修改已有冻结协议。它与下节 ReLU 前 top-k 标签方案是不同候选路线。

动机是 nonzero 标签不区分非零神经元的重要性强弱，且对几乎处处非零的激活不自然；固定 top-k 二分类也丢失标签内部的大小关系。这些是目标设计上的限制，不构成“排序必然优于充分训练的 nonzero 基线”的实验结论。

### 问题定义：一个模型，多种预算

对当前层、当前 token 的隐藏状态 x，学习分数向量 `s=f_theta(x)`，推理时使用 `S_k(x)=TopK(s,k)`。训练不必输入 k；同一 checkpoint 可用于多个 keep ratio。对同一 x 和固定平局处理规则，选择集合随 k 增大而嵌套；但不同稀疏率的多层 rollout 会改变后层输入，因此不能推断完整网络实际 mask 也必然嵌套。

这一设定最贴近 **Label Ranking（标签排序）**：固定神经元编号是待排序的“标签”，顺序依赖输入；可借鉴 **Learning to Rank（学习排序）**。它不是对已知数值运行排序算法，也不要求先引入可微排序算子。固定 k 训练的模型仍可在其他预算推理，但可能偏向训练截断位置；本候选优先从训练目标上避免绑定单个 k。

候选真实非负重要性：OPT 使用 `I_j=ReLU(z_j)`；SwiGLU 使用 `I_j=abs(silu(g_j)*u_j)`，即 down projection 输入幅值，而非仅 gate 前激活。这仍是激活重要性代理，未包含输出投影方向、抵消和闭环传播影响，不等于直接优化 NLL。

### 候选：重要性差距加权的成对排序

对真实重要性 `I_i>I_j` 的神经元对，基础排序损失可取：

```text
ell_ij = softplus(s_j - s_i)
w_ij   = I_i - I_j
L      = sum(w_ij * ell_ij) / sum(w_ij)
```

以上仅是候选形式，需明确有效 pair 集合、无有效 pair 时的零损失处理和 token 间聚合方式。

- **预测分数差**决定当前顺序排得如何；**真实重要性差**决定这一对关系值得多大训练权重。
- 不要求 `s_i-s_j` 等于 `I_i-I_j`，因此仍是排序学习，不是幅值回归。
- 相同真实重要性不强行排序，尤其零与零之间不学习任意补位顺序。
- 权重不含 k，可产生供不同预算截取的统一排序；它表示“若发生入选替换，重要性差多少”，不是每次顺序错误都会产生该损失。两者都入选时，交换不影响保留量。

例：`I_A=10, I_B=9, I_C=0.1`。若 B 和 C 各自相对 A 的反向预测分数差均为1，基础 loss 均约1.313；A/B 的权重为1，A/C 为9.9，未归一化 pair loss 分别约1.313和13.00。因而在同等预测错误下，优先纠正代价更大的关系；加权平均后保留的是相对权重，而非这两个绝对 loss 值。

术语边界：该 softplus 差分是经典 RankNet 式 pairwise logistic，数学上仍可表示为对分数差的 BCE；关键变化是从“独立成员资格”改成“相对偏好”监督，不宜称为彻底不用交叉熵。若要非交叉熵形式，可考虑 `max(0,m-s_i+s_j)` 的 margin-ranking hinge，尚未选定。简单差距加权是本讨论的适配思路，不等于标准 LambdaLoss。

### 备选与未决问题

- 预算无关的普通成对排序、重要性数值回归，以及多预算联合目标也可作为备选；当前未决定采用哪一种。
- 不宜穷举 O(d²) 个 pair；如何采样、大/近零重要性如何平衡，尚待确定。
- 需控制重要性长尾和不同 token/层的尺度。若同一 token 的所有权重除以公共尺度，随后又除以权重总和，该尺度会抵消；不能把两者误认为两项独立有效改动。是否按 token 分别归一化再平均，会改变 token 间权重，应明确设计。
- 全局秩相关不应成为唯一指标：完整顺序有错但 top-k 集合正确，与漏掉大值的后果不同。差距加权可能更贴近保留量，但效果未验证。
- 后续若获授权，应以**同一个 checkpoint 的多个 keep ratio**评估 coverage、端到端 ΔNLL/PPL及训练成本，并与充分训练的 nonzero 基线做受控比较。结构上支持多预算不代表所有预算都有好效果；不直接将跨协议历史结果作因果对照。

### 文献初查（2026-11-05）

本轮是定向检索，不是系统综述；主要核对页面、摘要及检索到的方法片段，未下载核验 PDF、未核验引用次数，也未证明这些方法对本项目有效。

| 来源 | 与本讨论的关系及核验边界 |
| --- | --- |
| Brinker & Hüllermeier, [Case-Based Multilabel Ranking](https://ijcai.org/proceedings/2007/112), IJCAI 2007, pp.702–706 | 官方页面与摘要已读取，区分多标签分类与排序；不是建议照搬 case-based 实现。 |
| Hüllermeier et al., [Label ranking by learning pairwise preferences](https://doi.org/10.1016/j.artint.2008.08.002), Artificial Intelligence 172, 2008, pp.1897–1916 | 搜索摘要支持问题定义；出版商直接访问403，未读全文。 |
| Burges et al., [Learning to Rank Using Gradient Descent](https://mlanthology.org/icml/2005/burges2005icml-learning/), ICML 2005, pp.89–96, DOI:10.1145/1102351.1102363 | 已读元数据与摘要页面；RankNet 的经典出处，页面有官方 PDF 入口。 |
| Wang et al., [The LambdaLoss Framework for Ranking Metric Optimization](https://research.google/pubs/the-lambdaloss-framework-for-ranking-metric-optimization/), CIKM 2018, pp.1313–1322 | 搜索摘要及公式片段用于理解按指标交换代价加权；页面抓取被导航截断，尚未全文核验。不可直接把搜索场景 NDCG 权重等同于本项目重要性差。 |
| Blondel et al., [Fast Differentiable Sorting and Ranking](https://proceedings.mlr.press/v119/blondel20a.html), ICML 2020, PMLR119:950–959 | 官方页面与摘要已读，提供[作者代码](https://github.com/google-research/fast-soft-sort)；可微排序松弛是备选工具，而非普通成对排序的必要条件。 |

## 2026-11-05：ReLU 前 top-k 标签想法（待验证）

### 用户提出的想法

用户认为当前按 ReLU 后激活构造 top-k 标签会让 predictor 学习大量零激活位置，建议改为按 **ReLU 前的数值大小**排序；其直觉是较大数值更可能激活。本次用户仅要求记录想法，未授权实现、启动新实验或修改正在运行的冻结矩阵。

### 具体定义与动机

记 `z=fc1_output`、`a=ReLU(z)`，对每层、每个 token 分别选择：当前标签为 `stable_topK(a)`；候选标签改为 `stable_topK(z)`，按有符号数值降序，**不是按绝对值排序**，仍保留固定 K 个正标签。当前规则见[标签实现](<../experiments/predictor/factorial_core.py#L107-L125>)。

例如 `z=[-8,-0.1,-3,5,2]`、K=3：ReLU 后为 `[0,0,0,5,2]`。当前方案选择编号3、4、0（零值并列按编号补位）；候选方案选择3、4、1（补入更接近激活阈值的负值）。两者对该输入保留的真实激活相同，但训练监督不同。

### 已知性质与待验证假设

- 若正激活数不少于 K，两种排序在精确数值及相同并列规则下选择相同；若不足 K，差别在剩余非正值位置如何补位。实际缓存量化可能额外引入零值或并列，验证时需控制数值口径。
- 候选方案消除的是零值区域中按编号补位的任意性，**不消除固定 K 带来的零激活正标签**，也基本不改变 top-k 的正例比例及类别权重。
- 当前输入上，`z>0` 才激活，负值当前不会贡献输出。接近零意味着距激活阈值更近，但输入扰动后是否转正仍取决于扰动方向及幅度，不能直接当作已证明的激活概率关系。
- 待验证假设：ReLU 前排序保留了负值大小信息，可能比截断后的补位规则更容易被当前线性 predictor 学习，并改善稀疏闭环质量。尚无新实验结果，不能将其认定为当前 top-k 退化的已证实主因或修复方案。

### 后续验证建议（尚未授权执行）

优先小范围对照 nonzero BCE、ReLU 后 top-k BCE、ReLU 前 top-k BCE；保持数据、初始化、样本流、固定 K、4096次更新、选模与评估条件一致。仅改变候选组训练标签来源，最终仍以 ReLU 后真实激活的覆盖率及端到端 ΔNLL/PPL 判断收益，不把更高的候选标签命中率当作成功。采集前激活需要独立产物或明确版本，不能从已截断的 ReLU 后缓存恢复负值；不覆盖现有数据或更改原480矩阵。

## 2026-11-04 19:42：按原480矩阵继续执行

用户明确要求“按照原有的计划”，已启动原运行的全矩阵续跑，启动时为4/480配置、48/11040层任务完成、0失败。沿用主矩阵优先、model/corpus/layer/config顺序，不采用此前建议的种子优先或提前10%扩展顺序；已完成产物不重训。每层4096步、effective512/micro128、predictor FP32、全部32次valid与best/last双域512块评估均不变。

- screen：`opt_full480_20261104_1950`；[启动脚本](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/run_full_matrix_screen_20261104_1950.sh>)、[执行日志](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/full_matrix_screen_20261104_1950.log>)。
- [全矩阵预算](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/full_matrix_budget_20261104.json>)复用四模型校准及首批证据：全矩阵外推约240–481 GPU小时，中心321小时，不是实测完工承诺；磁盘按2.5TiB新增包络另留100GiB安全线，启动时空闲约3.95TB。
- cron每15分钟只读记录进度；错误即停，不自动重试或重写失败状态。运行中配置与层状态会更新，但[progress.json](<../outputs/opt_predictor_factorial_v1/experiment_first_20261104_61d49b3f/progress.json>)仅在执行器退出时刷新，实时进度应看监控快照及原始configs/checkpoint/eval索引。

## 2026-11-04：2×2首批正式结果（与下文历史结果分开）

- 用户授权的首批 **4/4完成**，正式矩阵 **4/480完成、476待运行、0失败**。配置为OPT-125M/WikiText/n256/k=.3/seed0/A–D；48个层任务和16项best/last双域评估全部完成并核验。完整层、4096更新、micro128/effective512、FP32及32次完整valid均未削减。
- **本批A最好，nonzero标签的A、C优于top-k的B、D。** A的WikiText/C4 ΔNLL为0.016296/0.035850，PPL比为1.016430/1.036500；importance改善top-k方案，但D仍不及A。这里只是一个模型、训练量与种子的观测，不能代替全矩阵结论。
- screen重启后执行器实测96.72分钟，CUDA reserved峰值2.316GiB；cron每15分钟检查，结束后清理本次条目。best均在4096步，与last权重及评估指标完全相同；仍完整执行了两类评估。详见[首批正式报告](<opt_predictor_factorial_first_batch_20261104.md>)和[完整16行结果](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/first_batch_results.csv>)。
- 下一步建议先补同设置另外两个配对种子；本次未自动启动余下476项。旧诊断失败与历史结果全部保留，不再追加通用恢复/审计平台。

### 执行前的恢复诊断与预算背景

- `experiment-v1`仅简化运行管理，不改科学协议，见[恢复修订](<opt_predictor_factorial_optimization.md#8-用户批准的-experiment-first-恢复修订2026-11-04>)及[运行接口](<../experiments/predictor/FACTORIAL.md#experiment-v1-supervised-batches-unchanged-scientific-protocol>)。
- 四模型代表层四方法各128步，参数、AdamW、sampler、RNG及选模字段与旧计算路径exact；四模型全层k=1检查通过。独立短训全层bank的best/last在8个valid块上的旧新评估指标exact。均为诊断，不支持方法效果结论；没有使用最终eval质量调参。
- 最终代码69项CPU测试通过；[一次有限独立检查](<../outputs/opt_predictor_factorial/recovery_diagnostics/review_20261104_99f521239f/review.json>)通过。代码身份为 `61d49b3fa8464c6dcfb84e04ad747b0aef2c521f8b178616c0fcd1413679c6e6`。旧审核FAIL未转PASS；恢复检查本身不授予正式运行权限，本次首批依用户另行授权执行。
- 执行前[实测与外推](<../outputs/opt_predictor_factorial/recovery_diagnostics/calibrate_20261104_remaining/cost_projection.json>)：首批约1.6小时，规划范围1.2–2.4小时；完整480矩阵中心约321 GPU小时，规划范围240–481小时。跨层、C4、其他训练量与k仍有明确外推；区间不是置信区间，首批完成也不代表完整长跑已实测。6.7B诊断训练/评估reserved峰值约12.0/15.2GiB。

下文为此前实验，预算和指标口径不得混入新矩阵。

## 实验目的

本实验验证 DejaVu 风格 predictor 是否能从当前层 hidden state 预测稀疏 mask，并在端到端 sparse forward 中接近 oracle mask 的效果。

这里不是再次证明 oracle 上下文稀疏性，而是验证 predictor 本身是否有效：

1. MLP predictor 是否能预测 top-k MLP neurons。
2. Attention predictor 是否能预测 top-k attention heads。
3. 用 predictor mask 做 sparse forward 后，LM loss 是否接近 dense/oracle sparse forward。

## 实验设置

- 数据集：`wikitext` validation。
- 模型：`opt-125m`, `opt-350m`, `opt-1.3b`, `opt-6.7b`。
- Predictor：两层低秩线性结构 `Linear(hidden, rank, bias=False) -> Linear(rank, target, bias=False)`，`rank=1000`。
- MLP keep fraction：`0.10`。
- Attention keep fraction：`0.50`。
- 125M/350M/1.3B：`seq_len=256`, `num_sequences=64`。
- 6.7B：`seq_len=128`, `num_sequences=32`，用于控制显存和运行成本。

训练数据和评估输出：

- `outputs/predictor_data/{model}/wikitext/`
- `outputs/predictors/{model}/`
- `outputs/predictor_eval/{model}_mlp/`
- `outputs/predictor_eval/{model}_attn/`
- `outputs/predictor_eval/{model}/`

## 闭环完成情况

四个模型均已完成数据收集、MLP predictor 训练、Attention predictor 训练、MLP-only 评估、Attention-only 评估、Combined 评估。

| 模型 | MLP checkpoints | Attention checkpoints | 评估配置 |
| --- | ---: | ---: | --- |
| opt-125m | 12 | 12 | 64 x 256 |
| opt-350m | 24 | 24 | 64 x 256 |
| opt-1.3b | 24 | 24 | 64 x 256 |
| opt-6.7b | 32 | 32 | 32 x 128 |

## 端到端结果

`oracle_delta` 表示 oracle sparse loss - dense loss。`predictor_delta` 表示 predictor sparse loss - dense loss。数值越小越好。

| 模型 | 模式 | dense loss | oracle_delta | oracle PPL ratio | oracle top1 | predictor_delta | predictor PPL ratio | predictor top1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| opt-125m | MLP-only | 3.9415 | 0.0044 | 1.004 | 0.958 | 2.7640 | 15.863 | 0.151 |
| opt-125m | Attn-only | 3.9415 | 0.1956 | 1.216 | 0.769 | 0.3603 | 1.434 | 0.700 |
| opt-125m | Both | 3.9415 | 0.1443 | 1.155 | 0.793 | 3.1454 | 23.229 | 0.123 |
| opt-350m | MLP-only | 3.7232 | 0.0222 | 1.022 | 0.893 | 1.8001 | 6.051 | 0.347 |
| opt-350m | Attn-only | 3.7232 | 0.1242 | 1.132 | 0.802 | 0.1935 | 1.213 | 0.754 |
| opt-350m | Both | 3.7232 | 0.1440 | 1.155 | 0.772 | 1.7017 | 5.483 | 0.348 |
| opt-1.3b | MLP-only | 3.2860 | 0.0008 | 1.001 | 0.991 | 4.3617 | 78.391 | 0.213 |
| opt-1.3b | Attn-only | 3.2860 | 0.0271 | 1.027 | 0.875 | 0.0496 | 1.051 | 0.839 |
| opt-1.3b | Both | 3.2860 | 0.0234 | 1.024 | 0.877 | 4.1821 | 65.501 | 0.214 |
| opt-6.7b | MLP-only | 3.3420 | 0.0019 | 1.002 | 0.996 | 4.0718 | 58.660 | 0.155 |
| opt-6.7b | Attn-only | 3.3420 | 0.0258 | 1.026 | 0.897 | 0.3912 | 1.479 | 0.765 |
| opt-6.7b | Both | 3.3420 | 0.0250 | 1.025 | 0.898 | 4.2378 | 69.258 | 0.123 |

## 分类指标

下表是 per-layer 指标均值。MLP 随机 top-k baseline 约为 `mlp_keep_frac=0.10`，Attention 随机 top-k baseline 约为 `attn_keep_frac=0.50`。

| 模型 | 组件 | layers | recall@k | oracle coverage | predictor coverage | coverage recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| opt-125m | MLP | 12 | 0.383 | 0.988 | 0.674 | 0.677 |
| opt-125m | Attention | 12 | 0.800 | 0.743 | 0.685 | 0.827 |
| opt-350m | MLP | 24 | 0.463 | 0.976 | 0.648 | 0.657 |
| opt-350m | Attention | 24 | 0.848 | 0.748 | 0.716 | 0.886 |
| opt-1.3b | MLP | 24 | 0.321 | 0.998 | 0.770 | 0.771 |
| opt-1.3b | Attention | 24 | 0.860 | 0.783 | 0.753 | 0.906 |
| opt-6.7b | MLP | 32 | 0.240 | 0.999 | 0.660 | 0.660 |
| opt-6.7b | Attention | 32 | 0.851 | 0.780 | 0.747 | 0.899 |

## 初始 wikitext 小样本结论

以下结论对应最初的 wikitext 小样本闭环，后续 C4 大样本实验对 MLP predictor 的判断做了修正。

1. Oracle MLP 稀疏路径非常强，但 wikitext 小样本下的 MLP predictor 无法端到端复现 oracle 效果。

MLP-only 下，四个模型的 oracle loss delta 都很小，尤其 1.3B 和 6.7B 分别只有 `0.0008` 和 `0.0019`。这说明从真实 MLP activation 构造 top-k mask 时，保留 10% neurons 基本可以维持 dense 输出。

但 predictor mask 的 loss delta 很大：125M 为 `2.7640`，350M 为 `1.8001`，1.3B 为 `4.3617`，6.7B 为 `4.0718`。因此在该小样本设置下，MLP predictor 不能直接用于端到端稀疏推理。

2. Attention predictor 明显更有效。

Attention-only 下，predictor loss delta 分别为：

- 125M：`0.3603`
- 350M：`0.1935`
- 1.3B：`0.0496`
- 6.7B：`0.3912`

Attention predictor 的 `recall@k` 稳定在 `0.80` 到 `0.86`，明显高于随机 baseline `0.50`。端到端上，1.3B 最接近 oracle，6.7B 在当前较小样本设置下退化更明显，但仍远好于 MLP predictor。

3. Combined 结果主要被 MLP predictor 拖垮。

Combined 模式中，oracle loss delta 仍然很小或可接受，但 predictor loss delta 和 MLP-only 基本同量级。说明 attention predictor 的收益被 MLP predictor 的错误 mask 覆盖，当前不应把 combined predictor 作为有效稀疏推理方案。

4. 只扩大模型规模没有自动修复 MLP predictor 问题。

MLP predictor 的分类 `recall@k` 在 350M 达到 `0.463`，但 1.3B 和 6.7B 分别降到 `0.321` 和 `0.240`。这说明在训练数据和训练预算很小的设置下，单纯扩大模型规模不会自动带来更好的 predictor。

## 对 MLP predictor 失败的判断

当前 MLP 训练标签是 DejaVu 风格的 `importance > 0`，而推理时使用 predictor logits 的 top-k neurons。这个设置存在明显错配：

- 对 GELU/ReLU 后非零 activation 来说，positive label 可能非常密集。
- BCE 训练目标鼓励区分正负，但推理真正需要的是 top-k 排序质量。
- `importance > 0` 没有直接表达“大 activation 比小 activation 更重要”。
- sparse forward 中 predictor 使用的是被前面 sparse mask 改变后的 hidden state，存在分布漂移和错误累积。

因此，MLP oracle 很好但 MLP predictor 端到端很差是合理结果，不应解读为 MLP 本身没有可利用稀疏性。

## MLP 训练轮数消融

为验证“MLP predictor 失败是否只是 epoch 不够”，补充了 `opt-125m` 的 MLP-only 20 epoch 训练。新 checkpoint 和日志保存在：

- `outputs/predictors_epoch20/opt-125m/`
- `outputs/predictors_epoch20/opt-125m/mlp/logs/`
- `outputs/predictor_eval_epoch20/opt-125m_mlp/`

训练日志新增每 epoch 的 `train_loss`, `val_loss`, `train_weighted_loss`, `val_weighted_loss`, `recall_at_k`, `coverage_recall`，可直接比较 train/val 曲线。

| 设置 | mean best recall@k | mean val loss | mean val weighted loss | predictor loss delta | predictor PPL ratio | predictor top1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 epochs | 0.384 | - | - | 2.764 | 15.863 | 0.151 |
| 20 epochs | 0.457 | 0.271 | 0.488 | 3.453 | 31.599 | 0.167 |

20 epoch 下，训练和验证 loss 基本同步下降，最后一轮均值为：

- `train_loss=0.273`, `val_loss=0.271`
- `train_weighted_loss=0.489`, `val_weighted_loss=0.488`
- `recall_at_k=0.457`, `coverage_recall=0.825`

这说明训练轮数增加确实提升了分类指标，并且没有明显 train/val 过拟合。但端到端 sparse forward 反而更差：`predictor_loss_delta` 从 `2.764` 增加到 `3.453`。

因此，当前证据不支持“主要是 epoch 不够”。更合理的解释仍然是：`importance > 0` BCE 训练目标和 top-k sparse forward 推理目标不一致。继续单纯加 epoch 可能提升 recall 或 coverage，但不保证改善端到端 LM loss。

## MLP top-k label 与 importance-weighted BCE 消融

为直接验证“把训练目标改成 top-k mask 是否能修复原方法错配”，在 `opt-125m + wikitext` 上补充了 MLP top-k label loss 实验；随后又加入 importance-weighted BCE，让较大的 activation importance 在 BCE 中占更高权重。

- 训练数据：`outputs/predictor_data/opt-125m/wikitext_train/`
- 评估数据：`wikitext` validation，`num_sequences=64`, `seq_len=256`
- 组件：只评估 MLP predictor
- 稀疏率：`mlp_keep_frac=0.10`
- 原方法：`mlp_label_strategy=nonzero`，即 `importance > 0`
- top-k 方法：`mlp_label_strategy=topk`，即每 token 的 oracle top-k neurons 为 positive label
- importance-weighted BCE：在 top-k label 基础上使用 `loss_type=importance_weighted_bce`，按 normalized importance 加权 elementwise BCE，并用 `coverage_recall` 选择 checkpoint

输出位置：

- 5 epochs top-k predictor：`outputs/predictors_mlp_topk/opt-125m/`
- 20 epochs top-k predictor：`outputs/predictors_mlp_topk_epoch20/opt-125m/`
- 5 epochs top-k + coverage selection predictor：`outputs/predictors_mlp_topk_coverage/opt-125m/`
- 20 epochs top-k + coverage selection predictor：`outputs/predictors_mlp_topk_coverage_epoch20/opt-125m/`
- 5 epochs importance-weighted predictor：`outputs/predictors_mlp_importance_weighted/opt-125m/`
- 20 epochs importance-weighted predictor：`outputs/predictors_mlp_importance_weighted_epoch20/opt-125m/`
- 50 epochs importance-weighted predictor：`outputs/predictors_mlp_importance_weighted_epoch50/opt-125m/`
- 100 epochs importance-weighted predictor：`outputs/predictors_mlp_importance_weighted_epoch100/opt-125m/`
- 5 epochs top-k eval：`outputs/predictor_eval_mlp_topk/opt-125m_mlp/`
- 20 epochs top-k eval：`outputs/predictor_eval_mlp_topk_epoch20/opt-125m_mlp/`
- 5 epochs top-k + coverage selection eval：`outputs/predictor_eval_mlp_topk_coverage/opt-125m_mlp/`
- 20 epochs top-k + coverage selection eval：`outputs/predictor_eval_mlp_topk_coverage_epoch20/opt-125m_mlp/`
- 5 epochs importance-weighted eval：`outputs/predictor_eval_mlp_importance_weighted/opt-125m_mlp/`
- 20 epochs importance-weighted eval：`outputs/predictor_eval_mlp_importance_weighted_epoch20/opt-125m_mlp/`
- 50 epochs importance-weighted eval：`outputs/predictor_eval_mlp_importance_weighted_epoch50/opt-125m_mlp/`
- 100 epochs importance-weighted eval：`outputs/predictor_eval_mlp_importance_weighted_epoch100/opt-125m_mlp/`
- 对比汇总：`outputs/predictor_eval_mlp_topk/opt-125m_topk_loss_compare.csv`
- checkpoint selection 对比：`outputs/predictor_eval_mlp_topk/opt-125m_topk_selection_compare.csv`
- importance-weighted BCE 对比：`outputs/predictor_eval_mlp_importance_weighted/opt-125m_importance_weighted_bce_compare.csv`
- importance-weighted BCE 长 epoch 对比：`outputs/predictor_eval_mlp_importance_weighted/opt-125m_importance_weighted_long_epochs_compare.csv`

| 方法 | checkpoint selection | epochs | mean recall@k | mean predictor coverage | mean coverage recall | predictor loss delta | predictor PPL ratio | predictor top1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nonzero BCE | recall@k | 5 | 0.375 | 0.658 | 0.661 | 2.918 | 18.513 | 0.139 |
| top-k BCE | recall@k | 5 | 0.649 | 0.504 | 0.506 | 4.623 | 101.809 | 0.039 |
| top-k BCE | coverage_recall | 5 | 0.622 | 0.526 | 0.527 | 3.981 | 53.574 | 0.058 |
| importance-weighted BCE | coverage_recall | 5 | 0.568 | 0.585 | 0.588 | 3.149 | 23.311 | 0.127 |
| top-k BCE | recall@k | 20 | 0.720 | 0.655 | 0.658 | 3.448 | 31.423 | 0.127 |
| top-k BCE | coverage_recall | 20 | 0.720 | 0.655 | 0.658 | 3.448 | 31.423 | 0.127 |
| importance-weighted BCE | coverage_recall | 20 | 0.660 | 0.698 | 0.702 | 2.674 | 14.503 | 0.234 |
| importance-weighted BCE | coverage_recall | 50 | 0.762 | 0.794 | 0.798 | 1.606 | 4.982 | 0.376 |
| importance-weighted BCE | coverage_recall | 100 | 0.799 | 0.855 | 0.860 | 0.600 | 1.822 | 0.588 |

结论：top-k label loss 明显提升了分类意义上的 `recall@k`，5 epochs 从 `0.375` 提升到 `0.649`，20 epochs 进一步到 `0.720`。但端到端 sparse forward 没有改善，反而比原方法更差。把 checkpoint selection 从 `recall@k` 改成 `coverage_recall` 后，5 epochs 的端到端结果有改善：`predictor_loss_delta` 从 `4.623` 降到 `3.981`，PPL ratio 从 `101.809` 降到 `53.574`；但仍明显差于 nonzero BCE 的 `2.918` / `18.513`。20 epochs 下 coverage selection 和 recall selection 结果相同，说明该设置中两者选到的 checkpoint 在端到端上没有差异。

importance-weighted BCE 比单纯 top-k BCE 更符合“保留 activation mass”的目标。5 epochs 时它把 `predictor_loss_delta` 从 top-k coverage 的 `3.981` 降到 `3.149`；20 epochs 时进一步降到 `2.674`，PPL ratio 为 `14.503`，已经略好于 nonzero BCE 5 epochs 的 `2.918` / `18.513`。继续扩大到 50 和 100 epochs 后，端到端指标持续改善：50 epochs 的 `predictor_loss_delta=1.606`、PPL ratio `4.982`，100 epochs 进一步到 `predictor_loss_delta=0.600`、PPL ratio `1.822`，top-1 agreement 也从 20 epochs 的 `0.234` 提升到 100 epochs 的 `0.588`。

这和原始 `importance > 0` BCE 形成了清楚对比：原始方法从 5 epochs 扩大到 20 epochs 时，分类指标提升但端到端 sparse forward 反而更差，说明它是在更充分地拟合一个和推理 top-k mask 不一致的目标；而 top-k label + importance-weighted BCE + `coverage_recall` selection 随 epoch 扩大时，分类指标和端到端 loss/PPL 同向改善，说明该目标更接近实际稀疏推理需要的 activation mass 保留。

但是它仍然远离 oracle：同一设置下 oracle MLP sparse 的 `loss_delta` 只有 `0.0044`，100 epoch importance-weighted BCE 仍有 `0.600`，PPL 增幅约 `82.2%`。因此，importance weighting 证明“按 activation magnitude 加权”方向是有效的，但在 `opt-125m + wikitext + mlp_keep_frac=0.10` 下还不足以让 MLP predictor 成为可用方案。

这说明在 `opt-125m + wikitext` 小样本设置下，单纯把 label 从 `importance > 0` 改成 top-k mask，以及单独把 checkpoint selection 换成 `coverage_recall`，都不足以修复 MLP predictor。更可能的问题是：

- top-k BCE 只关心 top-k 集合命中，不直接优化 activation magnitude 的排序质量。
- 很多层的 top-k recall 提升不等于保留了足够多的 activation mass；importance-weighted BCE 能改善这一点，但没有完全消除 sparse rollout 中的误差累积。
- sparse forward 中误差会逐层累积，单层 validation recall 与端到端 LM loss 不完全一致。
- wikitext/64 的训练样本仍然偏少，容易学到局部 top-k 分类模式，但泛化到 sparse rollout 时不稳。

因此，下一步比当前 BCE 变体更值得尝试的是 ranking/listwise loss、layerwise keep fraction 或端到端 proxy selection：让 predictor 直接优化 top-k 排序和 activation mass 保留，而不是只优化独立二分类。

## C4 大样本 MLP sweep

为进一步排除 wikitext validation 小样本和训练数据不足的影响，补充了 C4 路线：

- 训练数据：`c4` train，本地 shard，`num_sequences=512`, `seq_len=256`。
- 评估数据：`c4` validation，`num_sequences=64`, `seq_len=256`。
- 组件：只评估 MLP predictor，不启用 attention sparsity。
- 训练：每层 MLP predictor 训练 5 epochs，`rank=1000`, `lr=1e-4`, `batch_size=512`。
- Sweep：`mlp_keep_frac = 0.10, 0.20, 0.30, 0.40, 0.50`。

输出位置：

- `outputs/predictor_data/{model}/c4_train_512/`
- `outputs/predictors_c4_512/{model}/`
- `outputs/predictor_eval_c4_512/{model}_mlp_keep_*/`
- `outputs/predictor_eval_c4_512/{model}_mlp_keep_sweep.csv`

1. OPT-125M：扩大到 C4/512 后，MLP predictor 不再完全失效，但需要较高 keep fraction。

| keep | oracle_delta | predictor_delta | predictor PPL ratio | predictor top1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.004225 | 1.265321 | 3.544 | 0.472 |
| 0.20 | 0.000082 | 0.345671 | 1.413 | 0.709 |
| 0.30 | -0.000038 | 0.170287 | 1.186 | 0.790 |
| 0.40 | -0.000001 | 0.090491 | 1.095 | 0.838 |
| 0.50 | 0.000000 | 0.051079 | 1.052 | 0.878 |

125M 的可接受区间大约从 `mlp_keep_frac=0.40` 开始；`0.50` 时 PPL 增幅约 5.2%。这比原始 wikitext/64 训练明显改善，但 10% MLP 稀疏仍不可用。

2. OPT-350M：C4/512 下改善最明显。

| keep | oracle_delta | predictor_delta | predictor PPL ratio | predictor top1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.032233 | 0.315301 | 1.371 | 0.676 |
| 0.20 | 0.000238 | 0.066193 | 1.068 | 0.859 |
| 0.30 | -0.000026 | 0.017481 | 1.018 | 0.932 |
| 0.40 | -0.000001 | 0.006565 | 1.007 | 0.966 |
| 0.50 | 0.000000 | 0.001441 | 1.001 | 0.981 |

350M 的可接受区间可以放宽到 `mlp_keep_frac=0.20`；`0.30` 以后基本接近无损。这是当前最好的 MLP predictor 结果。

3. OPT-1.3B：相比 125M 有改善，但没有单调超过 350M。

| keep | oracle_delta | predictor_delta | predictor PPL ratio | predictor top1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.000586 | 1.310659 | 3.709 | 0.534 |
| 0.20 | -0.000083 | 0.312988 | 1.368 | 0.760 |
| 0.30 | 0.000008 | 0.100050 | 1.105 | 0.850 |
| 0.40 | 0.000000 | 0.038993 | 1.040 | 0.898 |
| 0.50 | 0.000000 | 0.017557 | 1.018 | 0.927 |

1.3B 的可接受区间大约从 `mlp_keep_frac=0.40` 开始，`0.50` 时 PPL 增幅约 1.8%。它明显好于 125M，但弱于 350M。由于 1.3B 的 predictor 输入维度和 FFN target 维度更大，而本轮仍只使用 512 sequences 和相同 5 epoch，当前结果不能证明“模型越大 MLP predictor 越好”；更像是 1.3B 对训练数据量和优化配置更敏感。

4. 综合判断：C4/512 证明 MLP predictor 有可用区间，但不是 DejaVu 论文中 10% keep 的强复现。

Oracle 在所有模型和 keep 配置下基本无损，说明 MLP activation 的 top-k 稀疏性仍然成立。真正的瓶颈仍是 predictor mask 质量。扩大数据和使用 C4 后，端到端效果显著改善，尤其 350M；但 `mlp_keep_frac=0.10` 仍然远离可用，说明当前 `importance > 0` 训练标签加 top-k 推理的错配还没有完全解决。

基于这个判断，后续继续补充了 `opt-1.3b` 和 `opt-6.7b` 的 C4/1024 与训练预算消融：

1. 把 C4 train 扩到 `num_sequences=1024`，确认 1.3B/6.7B 是否只是数据不够。
2. 在同一数据上比较 5 epochs 和 10 epochs，而不是只按模型规模外推。
3. 根据新结果再决定是否继续做 MLP top-k label、weighted ranking loss 或 layerwise keep fraction。

## C4/1024 与 1.3B 训练预算消融

为继续验证 1.3B 的 MLP predictor 是否主要受训练数据量限制，补充了 `opt-1.3b` 的 C4 train `num_sequences=1024` 实验，并在同一数据上比较 5 epochs 和 10 epochs。

输出位置：

- 数据：`outputs/predictor_data/opt-1.3b/c4_train_1024/`
- 5 epochs predictor：`outputs/predictors_c4_1024/opt-1.3b/`
- 5 epochs sweep：`outputs/predictor_eval_c4_1024/opt-1.3b_mlp_keep_sweep.csv`
- 10 epochs predictor：`outputs/predictors_c4_1024_epochs10/opt-1.3b/`
- 10 epochs sweep：`outputs/predictor_eval_c4_1024_epochs10/opt-1.3b_mlp_keep_sweep.csv`

1. 从 C4/512 扩到 C4/1024 后，1.3B MLP predictor 明显改善。

| keep | C4/512 predictor_delta | C4/1024 predictor_delta | C4/512 PPL ratio | C4/1024 PPL ratio | C4/1024 top1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 1.310659 | 0.435151 | 3.709 | 1.545 | 0.730 |
| 0.20 | 0.312988 | 0.089901 | 1.368 | 1.094 | 0.866 |
| 0.30 | 0.100050 | 0.027131 | 1.105 | 1.028 | 0.917 |
| 0.40 | 0.038993 | 0.011401 | 1.040 | 1.011 | 0.943 |
| 0.50 | 0.017557 | 0.005404 | 1.018 | 1.005 | 0.959 |

这说明前一轮 1.3B 弱于 350M，至少有相当一部分来自训练数据不足，而不是模型规模本身导致 predictor 更差。C4/1024、5 epochs 下，`mlp_keep_frac=0.30` 已经降到约 2.8% PPL 增幅，`0.40` 约 1.1%，`0.50` 约 0.5%。

2. 在 C4/1024 上继续训练到 10 epochs，1.3B 仍然继续改善。

| keep | 5 epochs predictor_delta | 10 epochs predictor_delta | 5 epochs PPL ratio | 10 epochs PPL ratio | 10 epochs top1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.435151 | 0.172703 | 1.545 | 1.189 | 0.822 |
| 0.20 | 0.089901 | 0.038026 | 1.094 | 1.039 | 0.908 |
| 0.30 | 0.027131 | 0.014233 | 1.028 | 1.014 | 0.941 |
| 0.40 | 0.011401 | 0.007140 | 1.011 | 1.007 | 0.957 |
| 0.50 | 0.005404 | 0.002773 | 1.005 | 1.003 | 0.969 |

这次结果修正了早期 wikitext/64 的判断：MLP predictor 不是完全不可用，而是对数据规模和训练预算非常敏感。在 1.3B、C4/1024、10 epochs 下，`mlp_keep_frac=0.20` 已经进入约 3.9% PPL 增幅，`0.30` 约 1.4%，`0.40` 低于 1%。但 `0.10` 仍然有约 18.9% PPL 增幅，还没有达到 DejaVu 论文中 aggressive MLP sparsity 的复现强度。

3. Oracle 仍然几乎无损，瓶颈继续集中在 predictor mask。

在 C4/1024 评估中，oracle sparse forward 在 `mlp_keep_frac >= 0.20` 时 loss delta 约等于 0；`0.10` 也只有 `0.000586`。因此 MLP activation 的 top-k 稀疏性依然成立。当前剩余问题不是“MLP 是否稀疏”，而是 predictor 是否能用足够少的数据、足够低成本预测到足够接近 oracle 的 mask。

4. 当前 1.3B 的可接受区间。

如果以端到端 LM loss/PPL 为准：

- `mlp_keep_frac=0.10`：仍不可接受，虽然比 C4/512 大幅改善。
- `mlp_keep_frac=0.20`：10 epochs 后变成可讨论区间，PPL 增幅约 3.9%。
- `mlp_keep_frac=0.30`：已经较稳，PPL 增幅约 1.4%。
- `mlp_keep_frac=0.40` 到 `0.50`：接近无损，但保留比例较高，真实加速空间会变小。

## C4/1024 与 6.7B 训练预算消融

为验证 MLP predictor 是否会随模型规模和训练预算继续改善，补充了 `opt-6.7b` 的 C4/1024 实验，并和 C4/512、wikitext 小样本结果对比。评估仍使用 `c4` validation，`num_sequences=64`, `seq_len=256`，只启用 MLP predictor。

输出位置：

- 数据：`outputs/predictor_data/opt-6.7b/c4_train_1024/`
- 5 epochs predictor：`outputs/predictors_c4_1024/opt-6.7b/`
- 5 epochs sweep：`outputs/predictor_eval_c4_1024/opt-6.7b_mlp_keep_sweep.csv`
- 10 epochs predictor：`outputs/predictors_c4_1024_epochs10/opt-6.7b/`
- 10 epochs sweep：`outputs/predictor_eval_c4_1024_epochs10/opt-6.7b_mlp_keep_sweep.csv`

1. C4/1024、5 epochs 已经让 6.7B MLP predictor 从“不可用”变成可用区间明显扩大。

| keep | C4/512 5ep predictor_delta | C4/1024 5ep predictor_delta | C4/512 5ep PPL ratio | C4/1024 5ep PPL ratio | C4/1024 5ep top1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 1.852778 | 0.223384 | 6.378 | 1.250 | 0.803 |
| 0.20 | 0.471875 | 0.039394 | 1.603 | 1.040 | 0.908 |
| 0.30 | 0.121208 | 0.013008 | 1.129 | 1.013 | 0.942 |
| 0.40 | 0.037576 | 0.006208 | 1.038 | 1.006 | 0.961 |
| 0.50 | 0.014015 | 0.002530 | 1.014 | 1.003 | 0.973 |

这说明 6.7B 早期 wikitext 小样本和 C4/512 的失败，主要不是模型规模本身的问题，而是训练数据和训练预算不足。C4/1024、5 epochs 下，`mlp_keep_frac=0.20` 已经只有约 4.0% PPL 增幅，`0.30` 约 1.3%，`0.40` 约 0.6%。

2. 在 C4/1024 上继续训练到 10 epochs，6.7B 进一步显著改善。

| keep | 5 epochs predictor_delta | 10 epochs predictor_delta | 5 epochs PPL ratio | 10 epochs PPL ratio | 10 epochs top1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.223384 | 0.029459 | 1.250 | 1.030 | 0.900 |
| 0.20 | 0.039394 | 0.005463 | 1.040 | 1.005 | 0.952 |
| 0.30 | 0.013008 | 0.002383 | 1.013 | 1.002 | 0.970 |
| 0.40 | 0.006208 | 0.001143 | 1.006 | 1.001 | 0.976 |
| 0.50 | 0.002530 | 0.000164 | 1.003 | 1.000 | 0.982 |

这是当前最强的 MLP predictor 复现结果。C4/1024、10 epochs 下，6.7B 的 `mlp_keep_frac=0.20` 已经接近无损，PPL 增幅约 0.55%；`0.30` 以后基本无损。即使 aggressive 的 `0.10`，PPL 增幅也从 5-epoch 的约 25.0% 降到约 3.0%。

3. 6.7B 显示出比 1.3B 更强的数据/训练预算收益。

同样 C4/1024、10 epochs 下，6.7B 全部 keep fraction 都优于 1.3B：

| keep | 1.3B 10ep predictor_delta | 6.7B 10ep predictor_delta | 1.3B 10ep PPL ratio | 6.7B 10ep PPL ratio |
| ---: | ---: | ---: | ---: | ---: |
| 0.10 | 0.172703 | 0.029459 | 1.189 | 1.030 |
| 0.20 | 0.038026 | 0.005463 | 1.039 | 1.005 |
| 0.30 | 0.014233 | 0.002383 | 1.014 | 1.002 |
| 0.40 | 0.007140 | 0.001143 | 1.007 | 1.001 |
| 0.50 | 0.002773 | 0.000164 | 1.003 | 1.000 |

这修正了早期 wikitext 小样本中的结论：在足够训练数据和训练轮数下，6.7B 的 MLP predictor 明显强于 1.3B。早期 6.7B 结果差，主要是训练样本太少和训练预算不足导致的。

4. 当前结论：MLP predictor 可以有效，但 10% keep 仍不是完全无损。

Oracle 在 C4 validation 上仍然几乎无损，说明 MLP top-k 稀疏路径成立。Predictor 侧，6.7B C4/1024、10 epochs 已经把有效区间推进到：

- `mlp_keep_frac=0.10`：可讨论，但仍有约 3.0% PPL 增幅。
- `mlp_keep_frac=0.20`：基本可接受，PPL 增幅约 0.55%。
- `mlp_keep_frac>=0.30`：接近无损，但真实加速空间会降低。

下一步应优先做两类实验：一是把同样的 C4/1024、10 epochs 设置补到 350M，检查 350M 是否仍然在小模型中异常强；二是对 6.7B 做 top-k label 或 weighted ranking loss，确认是否能把有效区间继续推向 `mlp_keep_frac=0.10`。

## Cross-layer MLP predictor 验证

为对齐 DejaVu 论文中“用第 i 层输入预测第 i+1 层稀疏性”的设定，补充了 cross-layer MLP predictor 实验。该实验暂不引入 top-k label、importance-weighted BCE 或其他改进，只使用原始 DejaVu 风格训练目标：

- 模型：`opt-1.3b`
- 训练数据：`c4` train，`num_sequences=1024`, `seq_len=256`
- 评估数据：`c4` validation，`num_sequences=64`, `seq_len=256`
- Predictor：低秩线性 `rank=1000`
- 标签：MLP `importance > 0`
- Loss：`pos_weighted_bce`
- 训练：10 epochs，`batch_size=512`, `lr=1e-4`
- 评估：MLP-only，`mlp_keep_frac=0.10..0.50`

Cross-layer 训练 target layers `1..23`，target layer `l` 的 MLP importance 由 feature `attn@(l-1)` 预测。为公平比较，同层基线也只评估 target layers `1..23`，而不是全层 `0..23`。

输出位置：

- Cross-layer predictor：`outputs/predictors_cross_layer_c4_1024_epochs10/opt-1.3b/`
- 同层公平评估：`outputs/predictor_eval_cross_layer_c4_1024_epochs10/same_layer_opt-1.3b_keep_*/`
- 跨层评估：`outputs/predictor_eval_cross_layer_c4_1024_epochs10/cross_layer_opt-1.3b_keep_*/`
- 对比表：`outputs/predictor_eval_cross_layer_c4_1024_epochs10/opt-1.3b_mlp_same_vs_cross_layer_compare.csv`

| 设置 | keep | predictor_delta | predictor PPL ratio | predictor top1 | mean coverage recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| same-layer | 0.10 | 0.044664 | 1.0457 | 0.8845 | 0.9651 |
| same-layer | 0.20 | 0.015344 | 1.0155 | 0.9343 | 0.9877 |
| same-layer | 0.30 | 0.006859 | 1.0069 | 0.9523 | 0.9930 |
| same-layer | 0.40 | 0.003836 | 1.0038 | 0.9645 | 0.9958 |
| same-layer | 0.50 | 0.002039 | 1.0020 | 0.9733 | 0.9975 |
| cross-layer | 0.10 | 0.072003 | 1.0747 | 0.8544 | 0.9424 |
| cross-layer | 0.20 | 0.021598 | 1.0218 | 0.9225 | 0.9798 |
| cross-layer | 0.30 | 0.011785 | 1.0119 | 0.9437 | 0.9889 |
| cross-layer | 0.40 | 0.006677 | 1.0067 | 0.9563 | 0.9932 |
| cross-layer | 0.50 | 0.003076 | 1.0031 | 0.9669 | 0.9959 |

结论：

1. Cross-layer predictor 有效，但弱于同层 predictor。

在所有 keep fraction 下，cross-layer 的 `predictor_delta` 和 PPL ratio 都高于同层基线。例如 `keep=0.30` 时，同层 `predictor_delta=0.006859`，cross-layer 为 `0.011785`；`keep=0.50` 时，同层为 `0.002039`，cross-layer 为 `0.003076`。这说明跨层输入确实包含下一层 MLP 稀疏性的可预测信号，但信号质量低于直接使用目标层输入。

2. Cross-layer 在较宽 keep fraction 下仍然可用。

`keep=0.30` 时 cross-layer PPL ratio 为 `1.0119`，`keep=0.40` 为 `1.0067`，`keep=0.50` 为 `1.0031`。因此，如果目标是验证论文中的跨层预测假设，本实验支持“可预测但有代价”的判断；如果目标是追求最小 loss delta，同层 predictor 仍然更强。

3. `keep=0.10` 仍然偏激进。

即使在当前较强的 `opt-1.3b + C4/1024 + 10 epochs` 设置下，cross-layer `keep=0.10` 的 PPL ratio 仍为 `1.0747`，高于同层的 `1.0457`。这说明跨层预测会进一步放大 aggressive sparsity 下的 mask 错误，暂时不应把 `0.10` 作为 cross-layer 可用区间。

4. Cross-layer 与同层的差距主要体现在低 keep fraction。

`keep=0.10` 时 cross-layer 相比同层多出约 `0.0273` loss delta；`keep=0.50` 时差距缩小到约 `0.0010`。随着保留比例提高，mask 错误被更多 neurons 覆盖，跨层和同层的端到端差距自然收敛。

## Cross-layer Attention predictor 验证

DejaVu 原论文 Figure 2 明确提到 attention 的 lookahead：给定第 `k` 个 block 的 MLP 输入，预测下一层 attention head 的稀疏性。原始代码 `reference/DejaVu/sparse_predictor/main_att.py` 也按这个方式实现：target attention layer `l` 的训练输入读取 `att_x_{l-1}.mmap`，标签读取 `score_norm_{l}.mmap`。

为验证 attention cross-layer，本实验沿用原始 DejaVu 风格训练目标，不引入 top-k label 以外的改进：

- 模型：`opt-1.3b`
- 训练数据：`c4` train，`num_sequences=1024`, `seq_len=256`
- 评估数据：`c4` validation，`num_sequences=64`, `seq_len=256`
- Predictor：低秩线性 `rank=1000`
- 标签：attention head importance 的 top-k，训练 `attn_keep_frac=0.50`
- Loss：`pos_weighted_bce`
- 训练：10 epochs，`batch_size=512`, `lr=1e-4`
- 评估：Attention-only，`attn_keep_frac=0.25,0.30,0.50`

Cross-layer 训练 target layers `1..23`，target attention layer `l` 由 feature `attn@(l-1)` 预测。为公平比较，同层 attention 基线也只评估 target layers `1..23`。

输出位置：

- 同层 attention predictor：`outputs/predictors_attn_c4_1024_epochs10/opt-1.3b/`
- 跨层 attention predictor：`outputs/predictors_attn_cross_layer_c4_1024_epochs10/opt-1.3b/`
- 同层评估：`outputs/predictor_eval_attn_cross_layer_c4_1024_epochs10/same_layer_opt-1.3b_keep_*/`
- 跨层评估：`outputs/predictor_eval_attn_cross_layer_c4_1024_epochs10/cross_layer_opt-1.3b_keep_*/`
- 对比表：`outputs/predictor_eval_attn_cross_layer_c4_1024_epochs10/opt-1.3b_attn_same_vs_cross_layer_compare.csv`

| 设置 | attn keep | oracle delta | predictor delta | predictor PPL ratio | predictor top1 | mean recall@k | mean coverage recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| same-layer | 0.25 | 0.618296 | 0.603472 | 1.8285 | 0.6314 | 0.7667 | 0.8000 |
| same-layer | 0.30 | 0.235668 | 0.266373 | 1.3052 | 0.7371 | 0.8076 | 0.8461 |
| same-layer | 0.50 | 0.030779 | 0.051278 | 1.0526 | 0.8750 | 0.8746 | 0.9209 |
| cross-layer | 0.25 | 0.618296 | 0.668320 | 1.9510 | 0.6110 | 0.7485 | 0.7806 |
| cross-layer | 0.30 | 0.235668 | 0.289578 | 1.3359 | 0.7289 | 0.7906 | 0.8286 |
| cross-layer | 0.50 | 0.030779 | 0.055983 | 1.0576 | 0.8702 | 0.8615 | 0.9094 |

结论：

1. Attention cross-layer predictor 有效，且在保守 keep fraction 下非常接近同层 predictor。

`attn_keep_frac=0.50` 时，同层 `predictor_delta=0.051278`，cross-layer 为 `0.055983`；PPL ratio 分别为 `1.0526` 和 `1.0576`。这说明上一层 attention 输入包含了下一层 attention head 稀疏性的足够信号，符合 DejaVu 的 lookahead 设计。

2. Cross-layer 略弱于 same-layer，差距在低 keep fraction 下更明显。

`attn_keep_frac=0.25` 时，same-layer `predictor_delta=0.603472`，cross-layer 为 `0.668320`；`0.30` 时分别为 `0.266373` 和 `0.289578`。跨层预测会带来额外 mask 误差，尤其在 aggressive sparsity 下更容易放大。

3. Attention 的可用 keep fraction 仍应偏保守。

虽然 attention oracle 在 `keep=0.25` 和 `0.30` 下已经能证明 head importance 有集中性，但端到端 loss delta 仍然偏大。当前 `opt-1.3b + C4/1024` 设置下，`attn_keep_frac=0.50` 是更合理的可用区间；`0.25/0.30` 更适合作为压力测试。

4. Attention cross-layer 比 MLP cross-layer 更贴近原论文的 lookahead 目的。

MLP cross-layer 在较高 keep fraction 下也有效，但 attention cross-layer 在 `keep=0.50` 下几乎不损失同层性能。这支持原论文中用 lookahead predictor 隐藏预测开销的动机：提前一层预测下一层 attention heads，可以在保留大部分端到端质量的同时给调度留出时间。

## 后续建议

优先修复 MLP predictor，而不是继续做真实 sparse kernel：

1. 增加 MLP top-k label 训练：把 label 改成每 token 的 top-k importance，而不是 `importance > 0`。
2. 增加 ranking loss 或 weighted BCE：让大 importance neuron 的排序权重更高。
3. 做 teacher-forcing 与 sparse-forward distribution shift 对比：分别用 dense hidden state 和 sparse hidden state 生成 predictor mask。
4. 单独验证 decode 场景：用 KV cache 下的 `[batch, 1, hidden]` hidden state 收集和评估 predictor。
5. 继续扩大训练数据量和训练轮数，重点看 `mlp_keep_frac=0.10` 是否还能进一步接近 oracle。

当前结论是：Attention predictor 已有复现价值；MLP predictor 在 wikitext/小样本设置下未通过端到端有效性验证，但在 C4/1024、1.3B 和 6.7B、10 epochs 下已经出现可用区间。尤其 6.7B 在 `mlp_keep_frac=0.20` 时 PPL 增幅约 0.55%，瓶颈从“完全失效”转为“如何把低 keep fraction 继续推近 oracle”。
