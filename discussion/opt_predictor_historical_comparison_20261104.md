# 现有 2×2 消融与早期 predictor 实验对比（2026-11-04）

## 比较范围与结论

本次只读核对原始产物，不重跑实验、不修改源码或运行中的训练。新实验使用已完成的 OPT-125M / WikiText train256 / seed0 / k=.3 的 A–D 首批结果；正在续跑的其他配置不作为已有结果。首批配置的完成状态见[配置清单第13–16行](<../outputs/opt_predictor_factorial_v1/experiment_first_20261104_61d49b3f/configs.jsonl#L13-L16>)。

**新实验质量明显好于早期 WikiText 小样本记录，但不是只换标签或损失的单变量改进。** 保留预算、训练量、更新次数、验证/评估池及数值和指标规则均有变化。可直接解释的方法差异是新 A–D 内部配对比较，而非新旧绝对差值。

## 1. 新首批结果：同条件的完整 2×2

全部12层 same-layer MLP predictor，attention dense；k=.3，每层3072个神经元保留922个。以下 ΔNLL 为 sparse−dense，PPL比为 exp(ΔNLL)，越低越好。best 均在4096步且与 last 相同，只列一份。

| 方法 | 标签 | 损失（均含类别 pos_weight） | WikiText ΔNLL | PPL比 | C4 ΔNLL | PPL比 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | nonzero | BCE | 0.016296 | 1.016430 | 0.035850 | 1.036500 |
| B | top-k | BCE | 0.538657 | 1.713703 | 0.881097 | 2.413547 |
| C | nonzero | BCE + importance | 0.018825 | 1.019003 | 0.041210 | 1.042071 |
| D | top-k | BCE + importance | 0.221547 | 1.248006 | 0.457704 | 1.580440 |

原始依据：[完整结果CSV](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/first_batch_results.csv>)、[首批报告](<opt_predictor_factorial_first_batch_20261104.md>)。C4 是 **WikiText 训练后的跨域评估**，不是 C4 训练。

本批 A 最好；B 比 A 差，D 比 C 差。importance 对 top-k 有益（D−B 的 ΔNLL 为 WikiText −0.317110、C4 −0.423394），对 nonzero 未观察到收益（C−A 为 +0.002529、+0.005360）。标签变化同时改变按标签统计的 pos_weight，因此不是固定类别权重下的纯标签效应。只有一个配对种子，不作显著性或全矩阵结论。

## 2. 早期结果分三类看

### 2.1 WikiText 标签/损失/epoch 消融：主要是 k=.1，而非 .3

均为 OPT-125M、WikiText validation 64×256-token 评估，MLP-only。

| 历史设置 | 选模指标 | epochs | ΔNLL | PPL比 |
| --- | --- | ---: | ---: | ---: |
| nonzero BCE | recall@k | 5 | 2.918498 | 18.513456 |
| nonzero BCE | recall@k | 20 | 3.531734 | 34.183183 |
| top-k BCE | recall@k | 5 | 4.623100 | 101.809164 |
| top-k BCE | coverage recall | 5 | 3.981059 | 53.573731 |
| top-k + importance | coverage recall | 5 | 3.148943 | 23.311409 |
| top-k + importance | coverage recall | 20 | 2.674333 | 14.502674 |
| top-k + importance | coverage recall | 50 | 1.605795 | 4.981821 |
| top-k + importance | coverage recall | 100 | 0.600168 | 1.822424 |

依据：[现存nonzero 5轮summary](<../outputs/predictor_eval/opt-125m_mlp/summary.json>)、[现存nonzero 20轮summary](<../outputs/predictor_eval_epoch20/opt-125m_mlp/summary.json>)、[top-k选模对比](<../outputs/predictor_eval_mlp_topk/opt-125m_topk_selection_compare.csv>)、[importance长训练对比](<../outputs/predictor_eval_mlp_importance_weighted/opt-125m_importance_weighted_long_epochs_compare.csv>)。

这些记录支持“top-k普通BCE不自动优于nonzero；importance能改善top-k”，与新首批方向一致。旧100轮importance比旧5轮nonzero好，不等于同预算importance方案必然最优；新实验补齐了 nonzero+importance 的 C 组并统一预算。

**历史数字不一致须保留说明：** [旧报告](<predictor.md#L150-L163>)写 nonzero 5/20轮为2.764/3.453，而现存对应summary为2.918498/3.531734。本对比采用现存原始summary；尚无证据确认不一致的具体原因，不推断为某次覆盖或某项代码变化。早期采集还存在[validation缓存](<../outputs/predictor_data/opt-125m/wikitext/metadata.json>)，不能把最初闭环与后来[train缓存](<../outputs/predictor_data/opt-125m/wikitext_train/metadata.json>)的标签消融视为同一批训练数据。

### 2.2 同模型、同 k=.3 的历史参照

| 设置 | 训练语料/收集块数 | 最终评估 | ΔNLL | PPL比 |
| --- | --- | --- | ---: | ---: |
| 旧nonzero 5轮 sweep | WikiText，小样本路线 | WikiText validation 64块 | 1.288684 | 3.628007 |
| 新A | WikiText train 256块 | WikiText test 512块 | 0.016296 | 1.016430 |
| 旧nonzero 5轮 C4/512 | C4 train 512块 | C4 validation 64块 | 0.170287 | 1.185645 |
| 新A（同一WikiText训练权重） | WikiText train 256块 | C4 validation 512块 | 0.035850 | 1.036500 |

依据：[旧WikiText k=.3 summary](<../outputs/predictor_eval/opt-125m_mlp_keep_0p30/summary.json>)、[旧C4 k=.3 summary](<../outputs/predictor_eval_c4_512/opt-125m_mlp_keep_0p30/summary.json>)。旧sweep未保存checkpoint内容哈希，不能仅凭 predictor_dir 证明它与该目录今天的权重完全一致，故只称保存的历史结果。

这排除了“所有提升都只是 .1→.3”的解释：即使同为 .3，记录也有很大差异；但仍不能从这些非配对实验中分离训练量、更新数或评估池各自的贡献。WikiText dense NLL 也从旧3.941495变为新4.020013，C4从旧3.385482变为新3.476048，明确不是同一评估池。

### 2.3 早期大模型 C4/1024 已有强结果

nonzero、C4 train1024、10轮、C4 validation64×256：1.3B 在 k=.3 时 ΔNLL=0.014233；6.7B 在 k=.3 时为0.002383，k=.1时为0.029459。依据：[1.3B结果](<../outputs/predictor_eval_c4_1024_epochs10/opt-1.3b_mlp_keep_sweep.csv>)、[6.7B结果](<../outputs/predictor_eval_c4_1024_epochs10/opt-6.7b_mlp_keep_sweep.csv>)。

因此不能概括成“早期predictor均失败，新消融首次有效”；新首批也不能与不同模型/语料/预算的历史最优值直接排名。

## 3. 配置与条件变化

| 维度 | 早期 WikiText 标签消融 | 新首批2×2 |
| --- | --- | --- |
| 结构/组件 | rank1000、两层无bias线性、same-layer全12层MLP | 相同；attention均不稀疏 |
| MLP保留率 | 主要 .1；另有nonzero .1–.5推理sweep | .3；top-k标签和importance权重也按.3定义 |
| 训练数据 | train缓存64×256；内部按sequence留5% valid | train256×256全用于训练；独立validation128×256 |
| 每层训练预算 | 5/20/50/100轮；按现有默认划分推导155/620/1550/3100次更新 | 固定4096次更新；effective batch512 token、micro128；32遍train256 |
| 选模 | 每轮内部valid；普通nonzero/top-k多按recall@k，importance按coverage | 每128步完整独立valid，共32次，全部按coverage选best；另报last |
| 最终评估 | WikiText validation64块，16,320个NLL目标 | WikiText test与C4 validation各512块，各130,560个NLL目标 |
| teacher采集/训练精度 | WikiText缓存metadata为BF16采集，训练载入后FP32；LM评估FP16 | teacher/cache FP16，predictor FP32，TF32关闭 |
| 类别权重 | 现有旧训练路径先对整个cache统计，包括内部valid | 仅实际train子集统计 |
| 配对与数值规则 | seed0路线；没有新协议那样的配对哈希证明；旧top-k/ties规则 | A–D初始化/样本流配对核验；稳定top-k、零分母处理、池来源与去重审计 |

旧更新数是根据64块、5% sequence holdout、batch512、不丢尾批推导：61块train=15,616 token，每轮ceil(15,616/512)=31步，不是日志直接记录的global_step。C4/512同理为486块train、243步/轮，5轮1215步。依据：[旧默认参数](<../experiments/predictor/train_predictor.py#L55-L85>)、[划分](<../experiments/predictor/train_predictor.py#L119-L138>)、[loader/类别权重/更新循环](<../experiments/predictor/train_predictor.py#L325-L389>)及[100轮脚本](<../scripts/predictor_train_125m_mlp_importance_weighted_epochs100.sh>)。新条件依据：[冻结协议](<opt_predictor_factorial_protocol.md>)、[实际配置](<../outputs/opt_predictor_factorial_v1/experiment_first_20261104_61d49b3f/configs.jsonl#L13-L16>)和[首批核验](<opt_predictor_factorial_first_batch_20261104.md#L5-L11>)。

## 4. coverage 同名但定义不同

旧eval的coverage recall为 `mass(pred∩oracle)/mass(oracle)`，新协议为 `mass(pred)/mass(oracle)`；旧训练valid的同名指标又采用后者。新旧eval都可提供dense teacher-forced机制指标，但不能把它们视为稀疏rollout覆盖率，也不能直接把数值增长当成模型能力的等口径提升。定义依据：[旧eval](<../experiments/predictor/hooks.py#L259-L281>)、[旧valid](<../experiments/predictor/train_predictor.py#L247-L265>)、[新机制统计](<../experiments/predictor/factorial_core.py#L257-L290>)。

早期summary中的attn_keep_frac=.5，若kinds只有mlp则不启用attention稀疏，**不代表MLP保留50%**。新旧均是hooks上的稀疏质量验证，不是实际稀疏内核加速测量。

## 最终解释

1. 新首批与早期的核心方法排序并不冲突：普通top-k标签仍不如nonzero，importance仍能改善top-k。
2. 新结果说明nonzero在更充分、统一的训练预算与30%保留率下可以很好，早期“nonzero目标错配导致失败”的解释应限定在其小样本/低保留率/短训练条件内，不能作为普遍结论。
3. 当前能归因的是新A–D内部的条件化配对差异；新旧巨大差值是多项条件共同改变后的描述性比较。其他模型、训练量、k与种子的结论仍须等待对应矩阵完成。
