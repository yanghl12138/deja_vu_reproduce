# OPT predictor 2×2 消融：冻结实验协议

## 1. 状态、目标与边界

- 协议标识：`opt-predictor-factorial-v1`。本文件固化本次任务中用户已批准的方案，不是实验结果或 D 组获胜声明；任何方法均可更好、相同或更差。
- 目标：在相同数据、初始化、样本顺序、更新次数和推理保留预算下，区分 nonzero/top-k 标签与额外 importance 加权的影响，并检验训练规模、模型规模和跨域效果。
- 原有 [Predictor 分析](<predictor.md>) 是历史证据，不混入本矩阵；原有 [CLI 说明](<../experiments/predictor/README.md>) 的 epoch、内部 valid 划分和旧 tie/零分母行为不自动满足本协议。
- 新入口或显式 `protocol_id` 隔离 v1；checkpoint、manifest、输出均写协议版本。旧 CLI 默认行为与历史产物不能被静默改写。不在本文承诺尚未实现的命令行参数。
- 仅允许必要的实验接口改动；禁止修改 [模型目录](<../models/opt/modeling_opt.py>) 或第三方库。本文任务只编写协议与索引，不实现训练代码。采用 hooks 的 dense-kernel 稀疏模拟，不声称实现稀疏内核或获得实际加速。

## 2. 冻结矩阵与比较单位

| 轴 | 冻结取值 |
| --- | --- |
| 模型 | `opt-125m` / `opt-350m` / `opt-1.3b` / `opt-6.7b` |
| 训练语料 | WikiText-103-raw-v1 / English C4 |
| 训练量 | 64 / 256 / 1024 个完整块，每块 256 tokens；即 16,384 / 65,536 / 262,144 token 样本 |
| 成对种子 | 0 / 1 / 2 |
| 方法 | A nonzero + pos_weighted_bce；B topk + pos_weighted_bce；C nonzero + importance_weighted_bce；D topk + importance_weighted_bce |
| 主保留率 | MLP `k=0.30`；attention 保持 dense，`attn_keep_frac=1.0` |
| feature/target | 全部 decoder 层、same-layer MLP；不做跨层、attention predictor 或层筛选 |
| 选模 / 最终评估 | 独立 valid 128 块 / 固定 eval 512 块，均为 256 tokens |

- 全层配置数为 `4×2×3×4×3=288`。层数依次 12/24/24/32，总和 92；每模型有 72 个全层配置，共 `92×72=6624` 个单层训练配置。初始化前断言本地权重实际层数和维度；不符则停止，不能悄悄调整计数。
- 6.7B 是同协议的**模型规模扩展**，不是另选最有利方法的特例；同样全 32 层、三种子、全部数据量。资源不足时报告未完成，不得用量化、小 rank、少层或少步结果冒充该配置。
- 扩展仅在固定训练量 256 块上增加 `k=0.10/0.50`：最多 `4×2×1×4×3×2=192` 个额外全层配置、4416 个额外单层配置。主矩阵优先；是否因资源未完成扩展必须明示。A 在不同 k 下标签/目标不变，可引用同一训练 checkpoint；不得把引用说成额外独立训练。B 的标签、C 的权重、D 的标签及权重随 k 改变，必须重训，不能仅改 eval k。
- 跨域：主矩阵每个训练配置均在本域及另一语料的固定 eval 池评估；共 576 个配置×评估域组合，best/last 分列后为 1152 个 checkpoint×域组合（相同文件可引用，dense/oracle 可复用），不新增训练配置。不得在跨域集上再选 checkpoint 或调权重。

## 3. 数据构造、隔离与来源契约

### 3.1 固定池与来源隔离

1. WikiText 使用官方 `train` 训练、`validation` 选模、`test` 最终评估；C4 使用官方 `train` 内按**规范化文档内容 SHA-256**分区，`int(hash,16) % 10 == 0` 为 valid 候选，其余为 train 候选，官方 `validation` 为最终 eval。
2. WikiText 原始 parquet **行不是文章**。仅记录可验证的文件、行、文本跨度与哈希，不宣称文章级隔离；没有可靠文章重建时，只能称官方 split 隔离及内容去重。C4 文档身份使用内容哈希，不能仅用可能重复的 URL 或文件内行号。
3. 文本哈希预处理固定为 Unicode NFC、CRLF/CR 转 LF、去除文本首尾空白；不折叠正文空格、不小写化。记录预处理版本及丢弃的空记录。分区后再 tokenize/拼块，严禁先混合 tokenize 再按 token 随机切 train/valid。
4. 每语料冻结一个去重后的 train 基础池 1024 块、valid 池 128 块、eval 池 512 块。基础池不足则继续按固定源顺序扫描、去重并补足；数据实际不足则失败，不重复填充、不缩小数目。两个语料的 valid/eval 不随训练量、方法、种子或模型改变；tokenizer hash 必须一致才可复用 token ID。
5. 固定源扫描：先冻结实际本地 shard 清单及内容校验和，文件路径字典序、文件内记录顺序。禁止每次运行隐式选择不同 C4 shard。所用模型/tokenizer 的路径、config 与权重分片哈希、tokenizer 版本和 special-token 设置均进入 run manifest。

### 3.2 去重、分块与嵌套子集

- 建池时同时检查规范化源内容哈希及 256-token 完整块哈希，去除池内重复和跨 train/valid/eval 的精确重复；跨语料也检查。冲突保留优先级固定为 WikiText eval、C4 eval、WikiText valid、C4 valid、WikiText train、C4 train，并按原源顺序补足较低优先级池。C4 同内容文档只保留一个分区；不能让重复副本跨 train/valid。
- 分块前按上述优先级消除完全相同的源记录；分块后再次检查 token 块冲突并丢弃低优先级块。保留完整审计记录。此规则保证精确内容及精确块去重，不声称排除了所有近重复、部分引用、上游预训练污染或 WikiText 未知文章重叠。
- 固定使用同一 OPT tokenizer，`add_special_tokens=False`，每个非空规范化源记录编码后追加一个 EOS；在每个池内部按固定顺序串接，按 256 不重叠分块，不 padding，尾部不足块丢弃。记录 EOS 的所属源。不得跨池拼接；每块保存完整来源跨度列表。若接口需要不同拼接语义，必须先修订协议版本，不能现场随意处理。
- 每个种子用独立的确定性 `subset` 随机流对同一 1024 块 train 基础池排列；64、256、1024 分别取同一排列的前缀，满足 `train64⊂train256⊂train1024`。最大训练集在三个种子间内容相同、顺序不同；较小集可以重叠，不当作独立数据集。A/B/C/D 共享该种子的全部 block/token ID 及顺序。
- 按用途从 `(protocol_id, seed, model_id, corpus_id, layer_id, purpose)` 的 SHA-256 派生整数随机种子，固定序列化为 UTF-8 JSON 数组、无额外空格；purpose 至少区分 `subset` / `init` / `sampler`。`subset` 不含 model/layer，保持跨模型同一数据；`init` 和 `sampler` 不含方法，初始化还不含训练量或 k，使可比配置共享初值。不要用进程随机化的 Python `hash()`。记录所用 RNG 算法、版本、派生值及初值 state hash。
- manifest 为每块记录 `pool, corpus, official_split, block_id, token_ids_hash, source_spans[{path, row_or_document_id, content_hash, token_start, token_end}], dedup_actions`，并写池清单及其 hash、subset 索引、样本序列 hash。特征/importance 分片须含对应 block/token 索引，不能只凭 shape 推断对齐。
- 来源簇优先定义为共享任何源记录/文档的块的连通分量。WikiText 只能称来源行簇，不称文章簇。无来源记录时，序列级 bootstrap 是带明确局限的退化方案；无法证明 train/valid/eval 隔离则不能作为正式结果。

## 4. 目标语义、top-k 与四组公式

### 4.1 feature 与 importance

- 对层 l 的 token t，feature 为该层 MLP 的当前输入表示：pre-LN OPT 取 `final_layer_norm` 的输入；post-LN OPT 取 `fc1` 的输入。具体 `do_layer_norm_before`、hook source 与 feature 维度记入元数据。不能误把 post-LN 的 350M 当成 pre-LN。
- `a[t,j]=abs(ReLU(fc1_output[t,j]))`，即 OPT MLP 非负中间激活重要性，不乘 fc2 权重范数、不换成 attention 重要性。收集时明确 float32 激活计算、float16 存储、读取后 float32 训练；所有方法共享相同缓存及量化到存储 dtype 后的数值。统计并记录存储下溢至零的数量，不对不同方法重新采样/收集。
- Predictor 固定无 bias 的 `Linear(h,1000) -> Linear(1000,d)`，无额外非线性、标准化或 dropout；logits 为 `z[t,j]`，同层预测同层全部 d 个中间单元。

### 4.2 稳定 top-k

定义 `K=max(1,min(d,round_half_even(d*k)))`。分数降序、分数完全相等时神经元索引升序，取前 K 个；不加 epsilon、噪声或随机 tie-break。`k=1` 返回全 True。非有限分数直接失败。

**同一稳定规则必须用于训练 top-k 标签、importance 权重归一化的 oracle 集合、valid/eval oracle mask、predictor logits mask 和线上稀疏 mask**；不能只改训练端而评估仍用未约定的 `torch.topk`。大量全零 token 的 ties 也按此处理；对 logits 的 sigmoid 与否不应改变排序，直接使用 logits。

### 4.3 权重和损失

对给定层、训练量、种子、标签策略，只在实际 train 子集上统计全部 token×neuron 标签：

```text
y_nonzero[t,j] = 1[a[t,j] > 0]
y_topk[t,j]    = 1[j in stable_topK(a[t,:])]
P = sum_train(y); Q = num_train_elements - P
p = min(100, Q / max(1, P))                 # 每层一个标量，非逐神经元权重
b(z,y;p) = -p*y*log(sigmoid(z)) - (1-y)*log(1-sigmoid(z))
m[t] = sum_j(a[t,j]*y_topk[t,j]) / K
w[t,j] = min(10, 1 + a[t,j]/max(m[t], 1e-8))
```

实际用稳定的 logits BCE 计算，不直接计算 log(0)。valid/eval 不参与 P、Q，不重新拟合 p。importance 归一化是当前 token 自身 oracle top-k 均值，不是从 valid/eval 学到的全局统计量；仅训练数据进入训练损失。全零 token 有 `w=1`。报告 p、P/Q、cap 命中比例、权重分布；P=0 或 Q=0 记录退化标签，保持公式而不是暗改平衡策略。

| 方法 | 标签 | 单个有效 batch 的训练目标 |
| --- | --- | --- |
| A | y_nonzero | `sum b(z,y_nonzero;p_nonzero) / (B*d)` |
| B | y_topk | `sum b(z,y_topk;p_topk) / (B*d)` |
| C | y_nonzero | `sum w*b(z,y_nonzero;p_nonzero) / sum w` |
| D | y_topk | `sum w*b(z,y_topk;p_topk) / sum w` |

- C/D **仍保留类别 pos_weight**，importance 不是替代类别权重；这是对既有 importance_weighted_bce 语义的延续。importance 权重与标签使用同一 k，即使 C 的 nonzero 标签不依赖 k。
- 梯度累积必须先累加有效 batch 的分子/分母，或作数学等价的缩放；不能平均各 microbatch 自己的加权均值，否则改变目标。普通 BCE 亦按实际元素数聚合。全程不使用 valid/eval 的类别比例。
- 标签改变会同时改变 P/Q 和 p，A→B 或 C→D 是**标签策略及其诱导的类别权重**的联合作用，不能声称是固定 p 的纯标签因果效应。新增固定 p 消融不在此矩阵内。
- 成对比较：B−A、D−C 检验标签策略变化；C−A、D−B 检验额外 importance；交互为 `(D−C)−(B−A)`。对 loss_delta 越低越好，对 coverage_recall 越高越好；报告原始带符号差及方向。D−A 只代表整体方案，不把它拆成未经检验的独立贡献。

## 5. 固定训练预算、验证与 checkpoint

- AdamW：rank=1000、lr=`1e-4`、weight_decay=`0.01`、betas=`(0.9,0.999)`、eps=`1e-8`，不使用 scheduler、梯度裁剪或早停。Predictor 参数、前后向与优化器状态使用 float32，TF32 关闭；预训练 LM 收集/eval 使用 float16，eval mode，无梯度。固定软件版本与确定性设置，不能因某组效果差而改数值精度。
- 每个单层配置 **4096 次成功 optimizer updates**；有效 batch=512 个 token 样本，不是 512 个序列。总暴露量 2,097,152 token 样本，64/256/1024 块相当于 128/32/8 遍。固定更新数隔离训练量效应，不能另按 epoch 训练。
- 每个 sampler epoch 对 train token 索引无放回排列，依次取批，耗尽后用同一确定性 RNG 流生成新排列；本协议训练量均能整除 512，无尾批。A/B/C/D 同一 `(model,corpus,n,seed,layer)` 的每一步索引、初始化和更新次数相同。microbatch 大小可因内存下降，但不得改变这条逻辑样本流。
- 以 step=128,256,…,4096 在完整独立 valid128 块上验证，共 32 次；记录 step=128/512/2048/4096 的学习曲线点（train/valid 损失、覆盖率、样本暴露量和时间）。不要求在 eval 集进行这些中途评估；最终集不为学习率或训练长度提供反馈。
- 统一选模指标为 valid 的 `coverage_recall`，即“预测保留重要性 / oracle top-k 保留重要性”，最大化。每层独立选 best，构成全层 best 配置；另构成全层 step4096 last 配置。不能按层混用 eval 表现挑 checkpoint。
- 每次验证固定 float64 累计分子/分母，先排除 oracle 分母为零的 token，再取**分子之和 / 分母之和**，不是逐 token ratio 的算术平均。不同验证 batch 的大小不影响结果。
- 单 token oracle 分母为零时该 token 不参与选模/coverage ratio，并计数 `zero_oracle_tokens`；全层 valid 分母为零时指标为 JSON null、该层 `selection_undefined`，不能填 1 或选“最优” checkpoint。保留 last 便于诊断，但该全层 best 配置不得标记完成。非有限值同样失败。
- 有效选模指标完全相同则保留较早 step，不设置后验“近似相同”阈值。未发生有效更新前的 step0 仅可作诊断，不能胜出。
- 至少保留 `best` 和 `last`；best/last 相同可以用引用避免重复文件。记录 milestone 指标，不强制另存所有中途权重。best/last 均在本域与跨域 eval 上报告，但主比较使用 valid 选出的 best；不得根据 eval 在 best/last 之间挑有利者。

## 6. 评估语义、聚合与统计

### 6.1 三条路径及端到端指标

同一固定 eval 块、相同 token 位置、相同模型 dtype/batch 上对比 dense、dense-pass oracle-topk mask 稀疏重跑、predictor 稀疏重跑。**Predictor 使用稀疏 rollout 当前层 feature 在线生成 mask**，不能把 dense feature 上提前录好的 predictor masks 当作线上闭环；dense-feature 分类指标单独注明 teacher-forced。oracle masks 由对应 dense pass 取得，作为离线上界参考，不伪装在线可得。

- attention 始终 dense；全部 MLP 层均施加 mask，不能用 `allow_missing_layers` 冒充全层完成。稀疏 mask 作用于 ReLU 后中间激活，保持 OPT 模型语义。
- 自回归 NLL 仅计每块位置 1..255 的预测目标，每块恰好 255 项；跨块不增加目标，共 `512×255=130560` 个 eval 目标。无 padding；若出现忽略标签，记录实际有效目标数并审查与协议是否一致。
- 聚合 `NLL=sum(all valid target negative log probabilities)/total_valid_targets`，不是 per-batch loss 或各块 PPL 的无权均值。`PPL=exp(NLL)`，`loss_delta=NLL_sparse−NLL_dense`，`PPL_ratio=exp(loss_delta)`；溢出写 null 加 overflow 标志，不生成非法 JSON Infinity。
- 主端到端指标：predictor/oracle `loss_delta`、PPL_ratio、top1 agreement；辅助：dense→sparse KL、logit MSE、绝对 NLL/PPL。KL 对相同有效目标位置、全词表求和后按目标 token 均值，logit MSE 按位置×词表元素均值。记录 numerator/count 以支持重聚合。

### 6.2 分类、coverage 与层权重

对全部 256 feature token 计算各层 `I_pred[t]=sum(a[t]*pred_mask[t])`、`I_oracle[t]=sum(a[t]*oracle_mask[t])`、`I_all[t]=sum(a[t])`。

- `coverage_recall_l = sum_t I_pred[t] / sum_t I_oracle[t]`，剔除 `I_oracle[t]=0` 的 token 并单独计数。与训练选模完全相同、使用相同稳定 top-k。理论上该指标不大于 1；超出仅可在记录的浮点舍入误差内，否则失败。
- `predictor_coverage_l=sum I_pred/sum I_all`，`oracle_coverage_l=sum I_oracle/sum I_all`；对相应零分母 token 排除并分别计数。precision/recall@K 对统一 oracle-topk mask 计算，**不以 nonzero 标签作为 A/C 独有评估目标**。
- 分类统计同时记录交集数、预测/Oracle 选中数、重要性分子分母及零分母 token/序列数。全零 token 的 recall@K 可按稳定 tie 集合计算但无重要性贡献，另提供非零 token recall，避免其主导解释。
- 主全层 coverage 摘要为**各层有效 coverage_recall 的等权宏平均**，同时报告有效层数及逐层值；所有层有效才称全层完整。另可提供 `micro_coverage_recall=sum_l,t I_pred / sum_l,t I_oracle`，明确该值隐含按层激活尺度和 oracle mass 加权，不能与宏平均混为一谈。全层端到端 NLL 没有逐层平均这一操作。
- 分类指标以 dense-feature teacher-forced 为标准；如另测稀疏 rollout feature 下的 coverage，独立字段和名称，不用于替代原 valid 选模口径。

### 6.3 种子与 bootstrap

- 每个模型/语料/训练量/k 分别报告 A/B/C/D 三个种子的值、均值、样本标准差（ddof=1）及上述配对差。每个差必须在相同 seed、eval 块、checkpoint 规则下先相减，禁止将独立误差条冒充配对误差。
- eval bootstrap 固定 2000 次、统计 RNG seed=2026。优先对来源簇重采样，簇内块整体进入；来源簇不可获得才按 512 序列抽样，禁止 token bootstrap 夸大独立样本数。相同重采样索引用于所有方法和种子。报告簇数及大小分布；若连通拼块导致仅有一个来源簇，CI 写 null 和 `insufficient_clusters`，不能明知来源相关仍切成 token/序列以制造窄 CI。
- 对 NLL/PPL_ratio、coverage 比率，每次重采样均从 numerator/count 重算；先计算每种子的配对差，再对三种子等权平均，给出 bootstrap 2.5%/97.5% percentile CI。该 CI 描述固定三次训练下 eval 来源变化，不能当作大量独立训练重复的置信度；另给三种子配对差的标准差。
- 不把 6624 层当作 6624 个独立训练重复。不从多个 k、模型或语料中只挑显著者；全面报告预定对比及交互，若补显著性检验则标明探索性及多重比较方法。

## 7. 数值正确性与准入门槛

正式采集、训练和评估前，独立验证人员在 CPU/tiny 或小模型构造用例验证接口；唯一 GPU runner 随后对四模型逐一校准。

1. **全保留**：同一输入先重复 dense 验证确定性；`k=1.0`、attention dense、全部 MLP 层 mask 为全 True，oracle 与 predictor 路径都应与 dense 精确一致：NLL_delta=0、logit_MSE=0、top1_agreement=1。检查 hook 确实执行，不能通过跳过整个稀疏路径获得假通过。
2. 若确有不可避免的数值路径差异，精确检查失败不得自动放行：保留原因和原始差异，独立审核通过后才可应用预先限定的数值门槛。float32 logits `atol=1e-5, rtol=1e-5`，float16 logits `atol=1e-3, rtol=1e-3`；两者还必须满足 `abs(NLL_delta)≤1e-5`、logit_MSE≤1e-6、平均 KL≤1e-6、top1_agreement=1。不在看到稀疏结果后放宽；不通过则阻断该模型。实际采用 exact/tolerance 模式写入输出。
3. 检查每 token mask 恰有 K 个 True、ties 的 CPU/GPU/分片一致、全零及非有限输入处理、nonzero 标签与 p 只用 train、权重 cap、分子分母聚合不受 batch 切分影响。
4. 小构造用例验证 microbatch 累积与有效 batch512 的梯度/一次更新一致（float32 `atol=1e-5,rtol=1e-5`），配对初始化和样本流 hash 相同；验证中断恢复与不中断运行的更新序列/最终状态一致。数值不一致必须解释并审核，不以相近 loss 自动替代。
5. 验证 manifest 隔离、嵌套关系、来源对齐、best 较早 tie 规则、零分母 null、last step4096、NLL 从逐块和目标数重算一致。任何指标非有限、mask 错位、缺层或泄漏都使正式配置失败，而非跳过坏样本后继续出完整结果。

## 8. 单 GPU 资源、成本与失败行为

### 8.1 唯一 runner 与内存方案

- 单 RTX4090 24GB、主机 RAM 31GiB；GPU 阶段全部串行，由一个 runner 持有排他锁，记录 PID、锁 owner、开始/结束时间。其他成员不得独立启动 GPU 训练、采集或评估。进程崩溃后检查 PID/进程状态才能处理陈旧锁，不能直接抢占仍活动的锁。
- 6.7B 不量化；LM float16 原始权重约 12.5GiB（按 6.7B 参数粗算），实际峰值包括加载临时副本、激活、logits、CUDA workspace 和全部 predictor。加载必须低 CPU 峰值；禁止先构造完整 float32 LM 副本再转换。采集/eval LM batch=1 序列起步，及时释放 logits/masks；训练时卸载 LM，仅加载一个层的 predictor 与数据分片。
- 缓存按 `model/corpus/pool/layer/shard` 增量落盘；收集按小 flush 窗口写盘，不累积全层/全池。训练分片/mmap/流式读取，仅当前 batch 转 float32；禁止将整个 6.7B 层缓存 concatenate 后整体 `.float()`。eval 分类指标可流式直接累计，不要求全量 eval 特征常驻或永久保存。
- 建议安全线：GPU 峰值不高于 22GiB、主机进程树 RSS 不高于 27GiB（保留系统余量）；记录实际 reserved/allocated 及 RSS，不能仅报理论 tensor 大小。磁盘同时检查剩余空间、inode、checkpoint/临时文件峰值。
- 处理顺序可按模型、语料、层组织，重用与方法无关的 cache；一层全部配置完成后可按有校验和的保留策略清理可重建 cache。不得删除唯一 best/last 或来源 manifest；删除前核验全部引用和恢复需求。模型/数据/seed 的调度顺序与预计完成数写预先生成的配置清单，不因中间结果调整。

### 8.2 成本预估与校准

以下为结构估算，不是实测时长或可行性保证。`N=1664×256` 表示一个语料的 1024 train+128 valid+512 eval；若全存 float16 feature+importance，则缓存量为 `N×(h+d)×2×L`。

| 模型 | 层数；h/d | 单层 predictor 参数 | 单语料全池缓存 | 一个全层配置 best+last 权重 |
| --- | --- | --- | --- | --- |
| 125M | 12；768/3072 | 3.84M | 36.56 GiB | 0.34 GiB |
| 350M | 24；1024/4096 | 5.12M | 97.50 GiB | 0.92 GiB |
| 1.3B | 24；2048/8192 | 10.24M | 195.00 GiB | 1.83 GiB |
| 6.7B | 32；4096/16384 | 20.48M | 520.00 GiB | 4.88 GiB |

- 两语料、四模型同时全存缓存约 1698GiB，**不作为可接受的默认方案**；6.7B 单层全池 float16 已为 16.25GiB，整体转 float32 达 32.5GiB，超过主机 RAM。应流式 eval 并按层/模型处理，不假设有无限磁盘。
- 主矩阵有 27,131,904 个 optimizer updates、13,891,534,848 次 predictor token 样本暴露。粗略训练算量 `6×batch×steps×rank×(h+d)` 按全部配置累加约 **969 PFLOP**，不含 BCE、数据搬运、32次 valid、LM采集/评估、checkpoint I/O。仅假设持续 10/30 TFLOP/s 时算术耗时约 27/9 GPU小时；这不是实测速度，实际总时长可大幅增加，不能拿它承诺完工时间。
- 全部主配置独立保留 float32 best+last 权重约 574GiB（未计优化器/日志，内容相同可引用减重）；192 扩展上界另约 383GiB。运行前须基于真实文件系统确认可用空间，不能在未核实磁盘时默认完整矩阵能落盘。
- 唯一 runner 在每模型选定固定层、256块条件测固定短步数及一次完整 valid，并在 valid 块上作小规模闭环校准，记录每步时间、峰值显存/RSS、cache I/O和checkpoint写盘速度，并外推总预算和最慢模型。校准仅使用 train/valid，不查看最终 eval 质量选配置。资源校准结果、执行清单和代码独立审核通过后才开启长跑；不足则向 captain 报告，不擅自裁剪矩阵。

### 8.3 OOM、重试与断点恢复

- OOM 先记录配置、阶段、step、batch、峰值内存、异常栈；释放本进程缓存并结束该阶段。可减小物理 microbatch、flush窗口、prefetch，并用等价梯度累积保持有效 batch512、样本流、总步数及目标分母不变。LM batch1 仍失败时允许已审核的非量化 CPU offload/按层加载，只作为资源策略，固定数学语义并重跑全保留检查。
- 不得偷偷降低 seq_len、训练/valid/eval 数量、rank、层数、步数，或改 k、dtype、模型精度。资源策略改变需记录版本和次数。一个配置最多两次资源策略重试（初试+2次）；仍失败标记 `oom` 并继续其他预定配置，不能无限重启或把较短 last 当完整结果。
- 每次 valid 后原子写可恢复状态，至少保存 predictor、AdamW、global_step、sampler epoch/位置、全部 RNG state、best metric/step、配置与数据/代码 hash。先临时写、校验、再原子替换；旧完整状态在新状态落盘前不删除。best/last checkpoint 含完整语义元数据；只有 last-step 参数而无 optimizer/RNG 的文件不称可训练恢复点。
- 恢复时核验协议、数据、代码、模型、超参数、sample-order hash，恢复到最后一次**完整成功的 update**；不重复计步，日志按 `(config_id,layer,step)` 去重。损坏文件/语义不匹配不自动接着跑，标记 `resume_mismatch`；若需重训，另立 attempt 并保留旧失败痕迹。
- NaN/Inf、泄漏、错误 mask、数值正确性失败不是普通 OOM；立即阻断受影响流程并要求审核，不能通过换种子、丢异常块或重选 checkpoint 修饰结果。

## 9. 产物 schema、完整性与成功定义

产物写入 gitignored `outputs/opt_predictor_factorial_v1/<run_id>/`；文档只链接/引用证据，不把原始大文件纳入版本控制。JSON 不允许 NaN/Infinity，未定义数值使用 null 并配 reason。至少提供：

| 产物 | 必需字段/作用 |
| --- | --- |
| `run_manifest.json` | schema_version、protocol_id、run_id、git commit及工作树diff hash、脚本hash、Python/torch/CUDA/driver版本、硬件、dtype/确定性设置、模型与tokenizer hash、数据清单hash、配置清单、资源校准、锁owner |
| `source_manifest.jsonl` / `pools.json` | 来源hash/跨度、官方split、哈希分区、去重删除及原因、block/token hash、固定valid/eval、seed前缀subset及其hash |
| `configs.jsonl` | config_id、model、corpus、n_blocks、seq_len、seed、method、label_strategy、loss_type、k、K、rank、层范围、预算、状态、attempt及错误；预先枚举288主配置和至多192扩展 |
| `layer_train.jsonl` | config_id/layer/step、samples_seen、train/valid普通BCE/posBCE/目标loss、p/P/Q、w统计、coverage各分子分母/零数、selection_metric、best_step、初始化/采样hash、时间及峰值内存 |
| `checkpoints/` | 层best/last与完整恢复状态；input/output维度、feature/target hook、协议/数据/代码hash、step/选模来源、参数state及校验和 |
| `eval_blocks.jsonl` | config_id、checkpoint_kind、eval_domain、block_id/source_cluster、path(dense/oracle/predictor)、NLL_sum/target_count、KL_sum、MSE_sum/count、top1_match/count；保留配对bootstrap所需原始统计 |
| `layer_metrics.jsonl` | config_id、checkpoint_kind、eval_domain、layer、block_id/source_cluster、K、selected/intersection数、I_pred/I_oracle/I_all、有效token及零分母计数；逐块逐层存储以支持bootstrap，另标识聚合行；明确teacher-forced或rollout |
| `results.csv` / `summary.json` | 逐配置seed原始指标、best/last、本域/跨域、宏/微coverage、NLL/PPL/ratio、配对差、seed均值/SD、bootstrap CI和单位、完成数/预期数/失败清单及原因 |
| `events.jsonl` | 锁、启动/退出、校准、OOM/重试、恢复、原子写验证、资源策略变动、审核准入记录 |

- 一个单层训练配置完成：数据审计通过、4096更新完成、32次valid齐全、best与last及可恢复元数据有效；退化但定义良好的指标如实记录。选模完全无定义的层不满足 best 完成要求。
- 一个正式全层配置完成：规定全部层完成，独立验证及全保留准入通过，best/last 在本域/跨域的固定512块均评估完成，schema与分子分母可复算。缺层、缺seed、缺域、短跑、只做teacher-forced均不得称闭环完整。
- 全实验成功是**执行与证据完整性成功**：主矩阵288配置全部满足上述定义、统计可复算；扩展单列计划/完成/失败数。科学结论不要求D优于A，更不要求显著、无损或达到某个预设质量阈值。
- 部分完成时输出精确 `expected/completed/failed/pending`（全层和单层均计），保留 `oom/data_error/correctness_failed/selection_undefined/resume_mismatch/interrupted` 等状态与原因；只在配对齐全子集中作该项比较，并同时给出缺失清单。不得把一个种子的最佳值当三种子均值，也不得把子集报告写成全矩阵结论。

## 10. 冻结后的交付顺序

1. 本协议与索引冻结；最小实验接口实现严格引用协议版本，保留旧CLI行为。
2. 独立验证和独立代码审核（实现者不得自审通过）；接口缺口、数值失败先修复再审核。
3. 唯一 GPU runner 完成四模型资源校准与全保留检查，公布磁盘/时长外推及执行清单。
4. 串行采集、训练、固定valid选模与本域/跨域评估；主矩阵优先，扩展资源状态透明。
5. 独立统计与证据审计：从manifest/逐块统计重算，核对全部失败和缺失；全面给出成对比较，而不是只展示支持预设结论的结果。
