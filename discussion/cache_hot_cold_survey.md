# DejaVu 预取与权重冷热缓存：论文及社区项目调研

> 实验目的：**利用激活需求的时间局部性，协同设计 DejaVu 预取器与权重冷热缓存。**
>
> 调研日期：2026-11-02。对象：decode阶段由MLP neuron／attention组件需求驱动的**权重块**，不是跨token复用旧激活，不是KV cache淘汰。
>
> 阅读导航：先看第1、6、8节；论文完整元数据、证据等级、固定commit及检索限制见[来源索引](<cache_hot_cold_sources.md>)。本次仅调研与文档落盘，未实现新策略、未训练或跑性能实验。

## 1. 核心结论与推荐顺序

### 1.1 结论

1. **应把“预测即将要什么”与“长期值得留什么”拆开。** DejaVu提供跨层lookahead的需求预测；历史频率/recency决定驻留。最值得借鉴的组合是DynamicInfer的macro/micro分工、Mira的HOT/STAGE隔离，以及W-TinyLFU的“短窗试用+频率准入”。这不是要求一次实现三个完整系统。[P01](https://arxiv.org/html/2310.17157v1)、[P05](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0b9762d1f15c68057275fa18d384c1a8-Abstract-Conference.html)、[P11](https://arxiv.org/html/2609.38090v1)、[P14](https://arxiv.org/abs/1512.00727)
2. **冷热分离不能只有一份warmup后永久不变的热集。** 静态热集是必要基线，但需要对照能随上下文漂移的protected/probation或衰减热度策略；冷热晋升应主要由真实执行需求驱动，不能由预取到达自我强化。
3. **准入比“换一种淘汰顺序”更值得优先研究。** 冷块可能必须加载来服务当前计算，但不一定值得保留；预测块可以被拒绝预取，且不应自动赶走已证实热门块。TinyLFU、SLRU、S3-FIFO分别提供频率比较、试用分区和低开销过滤的设计思路。
4. **先减少差分搬运，再研究是否搬得及时。** 候选预取集合应为预测需求减去已ready及已在途对象；不是每步重载全部选中权重。NeuroPrefetcher提供直接例子，但其82–85%相邻复用率是特定模型/稀疏定义的结果，不能套到本项目。[P06](https://arxiv.org/html/2608.22643v1)
5. **优化目标应是阻塞时间和端到端延迟，而非单独命中率。** ProMoE的GoodPred将准确性与及时性相乘；高准确但太晚、命中率提升但管理/误预取成本更高，都可能使系统更慢。[P08](https://arxiv.org/html/2410.22134v3)
6. **必须区分CPU算冷权重与搬冷权重到GPU。** PowerInfer/Fiddler大量利用前者；本项目目前驻留模拟对应的权重搬运模型不能直接援引其速度收益。[P02](https://arxiv.org/html/2312.12456v2)、[P09](https://arxiv.org/html/2402.07033v3)

### 1.2 最小有用的研究路线

| 优先级 | 建议 | 要验证的具体问题 |
|---|---|---|
| P0 | 校准当前模拟器口径，固化oracle demand trace；补reuse distance/工作集分布 | 是真实短期复用、长期热点，还是粗块/零值ties带来的表象？指标是否真为全模型每token？ |
| P1 | 现有4策略 + 双段SLRU + 衰减LFU/频率准入；容量严格按字节 | 动态试用/保护是否优于warmup静态热集？提升来自准入还是淘汰？ |
| P2 | W-TinyLFU与S3-FIFO，ARC作自适应对照；不要立刻全套集成 | 频率过滤是否抵消突发新热点损失？复杂策略是否值得维护开销？ |
| P3 | 在表现最好的1–2种驻留策略上接独立STAGE与predictor预取 | 误预取污染、提前量、带宽竞争是否改变策略排序？ |
| P4 | 真实异步I/O和稀疏kernel、端到端质量/延迟；再探索CPU fallback | 理论搬运减少是否真的转化为TPOT下降？ |

**建议的首个候选不是“永久HOT+LRU”升级版，而是：真实需求驱动的probation/protected缓存 + 有硬预算的预测STAGE。** 先用双段SLRU解释机制，再测试频率准入是否必要；本建议尚待实验验证。

## 2. 统一问题定义：缓存究竟管理什么

对token `t`、层 `l`：

- `U(t,l)`：oracle定义下的重要组件集合，用于离线评价；在线不能直接获得未来U。
- `E(t,l)`：实际执行mask需要的权重块集合。oracle回放中由U映射得到；predictor稀疏执行中由当前执行mask得到。
- `P(t,l)`：提前预测的块候选，可能与最终执行需求E不同。
- `R_ready(t,l)`：在计算开始前已完成加载、内容有效的驻留块；`I(t,l)`为在途块。
- 缺失预取候选：`P − (R_ready ∪ I)`；最终需求缺失：`E − R_ready`。命中必须在需求事件时判断，不能等加载完再追记为命中。

同一权重在不同token可复用的是**值不变的参数**。激活和mask描述输入相关的需求，不是被缓存复用的推理结果。

### 2.1 权重单位与布局

当前OPT一neuron逻辑包为`fc1`一行+`fc2`一列+`fc1` bias：

```text
bytes_per_neuron = (2 * hidden_dim + 1) * bytes_per_weight
block_id = neuron_id // block_neurons
```

这与LLM in a Flash将同一neuron对应上下投影打包的思路相近，但**逻辑上算成一包不等于物理上已经连续存储**。原checkpoint中的`fc2`列可能是跨行strided访问，真实实现还需repack、转置或gather，计入这些开销。[本地布局](</home/yang/projects/swap/deja_vu_reproduce/experiments/decode_sparsity/run_weight_residency_sim.py#L147-L179>)、[P03 §3.2](https://arxiv.org/html/2312.11514v3#S3.SS2)

SwiGLU扩展通常需要gate/up行与down列，另计quantization scales、对齐和布局元数据；不能继续使用OPT的两矩阵公式。GQA attention共享KV投影也不能按每query head独立计费。本轮建议优先MLP，不把KV-group选择直接当作完整attention权重省载证明。

### 2.2 热的含义应拆成三个时间尺度

| 时间尺度 | 可观察信号 | 典型用途 | 风险 |
|---|---|---|---|
| 离线／跨请求稳定热点 | 独立校准数据上的activation频率 | 启动先验、初始放置 | 域偏移、与本次请求不匹配 |
| 请求／窗口热点 | 过去W步频率、EWMA、重复命中 | HOT/protected驻留与降级 | 历史过长适应慢，过短抖动 |
| 当前及近未来需求 | predictor分数、ready状态、deadline | STAGE预取、优先调度 | 误预取、来不及、挤占缓存 |

“高activation magnitude”不是“长期高频”；“高频”也不是“下一次马上用”。全窗口always-on/never-on统计是事后描述，不能作为同窗口在线标签。

## 3. 稀疏权重系统：哪些机制能直接借鉴

| 工作 | 缓存/放置与冷热策略 | 预取和数据流 | 对本项目的价值与限制 |
|---|---|---|---|
| **DejaVu，ICML 2023** | 主要解决输入相关组件稀疏预测与高效执行，不是完整的跨CPU/GPU冷热替换算法 | 利用跨层hidden state缓变异步lookahead | 提供“早知道需求”的基础；需另加容量、驻留、传输与误预取控制，不能把原论文内存I/O与PCIe/SSD搬运等同 |
| **PowerInfer，SOSP 2024** | 离线频率+硬件约束ILP，将热neuron权重放GPU、冷neuron放CPU | CPU/GPU各算自己持有的预测活跃neuron，再合并结果 | 强静态冷热基线与跨层预算参考；核心不是在线LRU，也非miss必搬GPU；ReLU型模型收益更明显 |
| **LLM in a Flash，ACL 2024** | 保留最近k token预测需求的权重并集；attention等固定驻留 | 只加载窗口增量；同neuron上下投影bundling；预分配、尾部填洞 | 最直接的recent/window依据；窗口并集大小会变，不是天然固定字节容量缓存；Flash的块/并发选择要重测 |
| **PowerInfer-2，2024** | fixed/hot/cold三区；hot按cluster、cold按neuron分别LRU；随batch调分区 | hot顺序读、cold小随机读，CPU/NPU分工与cluster流水线 | 同时支持“冷热有不同粒度”和“cold也需要cache”；不是HOT永久pin，不应机械照搬手机UFS调度 |
| **DynamicInfer，ICLR 2026** | macro历史热neuron驻留+micro预测需求迁移；低分淘汰，逐层贪心 | 跨层预测，容量与可隐藏传输时间共同约束 | 与本题最直接的CPU–GPU协同先例；其负载感知稀疏阈值是额外机制，须单独消融，不能只归因缓存 |
| **NeuroPrefetcher，ICPP 2026** | dense prefix常驻；sparse suffix每层active-row buffer，前后active set差分更新 | layer-0后预测后续层；NVMe neuron-major读，pinned staging与scatter，dense prefix掩蔽I/O | 最直接的“预测+驻留差集”工程例子；主要active-set复用而非长期LFU；部署是Jetson统一内存+NVMe，与独显PCIe场景不同 |

来源：[P01](https://arxiv.org/html/2310.17157v1)、[P02](https://arxiv.org/html/2312.12456v2)、[P03](https://arxiv.org/html/2312.11514v3)、[P04](https://arxiv.org/html/2406.06282v3)、[P05正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/file/0b9762d1f15c68057275fa18d384c1a8-Paper-Conference.pdf)、[P06](https://arxiv.org/html/2608.22643v1)。证据范围见来源索引。

### 3.1 DynamicInfer：最接近本题的历史与预测融合

附录E.3用`v(l,i)=a(l,i)+λ f(l,i)`表达当前激活与历史频率的联合重要性；热项加驻留约束，剩余neuron按重要性贪心放置，同时限制新增传输在前方计算窗口内完成。逐层预算沿用离线分配，不是实时求解全局ILP。

可迁移的是**保留决策同时看长短期、迁移同时看时间预算**。不可未经验证照抄的是二值预测与历史频率的尺度、λ、频率阈值，以及改变CPU/GPU稀疏阈值的质量约束。预测分类错误约束不是PPL保证；本项目应先固定执行mask，只研究缓存。

### 3.2 LLM in a Flash：window与物理布局必须一起看

其windowing保留最近需求，不是旧激活；bundling主要将同一neuron对应的上下投影连续放置，减少读请求/放大单次有效块。论文还报告“把每个neuron与最共激活的朋友打包”可能重复带入公共热neuron的负结果。因此不能从共激活相关性直接推出任意聚类布局都省I/O。

对本项目应同时报：有效需要的neuron字节、按块读的字节、实际请求数和管理开销。块变大可能提升命中率/吞吐，却增加过取甚至挤出更有价值数据；不能只看其中一项。

### 3.3 不同论文的“局部性很强”不能直接合并

PowerInfer报告特定大模型的全局热点集中；DynamicInfer在其ReluLLaMA分析中强调sentence/token间活跃集差异；NeuroPrefetcher报告其稀疏方案下82–85%的相邻活跃neuron复用。这些结果涉及不同模型、稀疏阈值/centroid、keep比例、层与统计量，既不能平均，也不能当作对同一现象的直接矛盾实验。

本地至少同时测：随机keep-frac基线、按频率独立采样基线、lag overlap、reuse distance、窗口工作集，以及实际cache命中。若只有全局偏斜而无短期增益，HOT可能够用；若只有短期突发，永久热集可能反而伤害。

## 4. MoE专家缓存：重点借鉴机制，不照搬粒度

MoE在router运行后有明确expert真需求；dense模型的DejaVu组件需求通常只有oracle或预测近似。expert级大块的调度和准入经验可迁移，但启动/同步/元数据成本占比与小neuron block不同。

| 工作 | 驻留、冷热与淘汰 | 与预取的配合 | 最值得借鉴／必须避开的误读 |
|---|---|---|---|
| **MoE-Infinity** | 请求级activation matrix；当前与历史请求相似匹配，估计使用/复用，结合层距离驱动优先级 | 下一层预取，早层驻留更重要（提前窗口短） | 请求局部性不等于全局LFU；每请求热点可能被跨请求聚合抹平；开源版主动声明不同于论文版 |
| **ProMoE** | per-layer LRU；预取和实际执行均可更新recency | CPU predictor、stride；precise高优先级；chunk边界切换、router后提前发现miss、先算ready专家 | GoodPred与调度比单纯命中率更关键；其预取touch行为可能污染LRU，是要比较的基线而非本报告默认建议 |
| **Fiddler** | 离线热门专家静态GPU放置；不是主打在线冷热替换 | 比较CPU算与传权重GPU算的成本，按token负载择路 | miss可走CPU计算，不必搬权重；公开代码是早于2025论文的特定原型 |
| **HybriMoE，DAC 2025** | MRS用router分数的TopP与历史平滑更新热度，而非只有二值hit计数 | 结合CPU/GPU/PCIe负载；后三层预测，按调度收益排序 | 可借鉴“概率以外看收益”和热度衰减；router logits不能直接当本项目预测概率 |
| **Mira，2026预印本** | 长驻HOT+短暂STAGE；窗口路由流量/来源反馈，周期有限次晋升淘汰 | i→i+2预测；HOT/在途去重，STAGE容量与有效期限制 | 最贴近投机与长期驻留隔离；CPU-served是CPU内存fetch，不是CPU算；INT8/kernel与缓存收益耦合，不能全归缓存 |

来源：[P07](https://arxiv.org/html/2401.14361v3)、[P08](https://arxiv.org/html/2410.22134v3)、[P09](https://arxiv.org/html/2402.07033v3)、[P10](https://arxiv.org/html/2504.05897v1)、[P11](https://arxiv.org/html/2609.38090v1)。

**迁移判断：** 先学习ProMoE的事件/优先级调度、Mira的隔离与受控重平衡；暂不引入MoE-Infinity的完整历史请求匹配器，也不先做HybriMoE全成本调度。前者可能在neuron维度引入过大状态与比对成本，后者需要实测CPU/GPU/I/O成本模型。

## 5. 通用缓存机制：准入、晋升、淘汰与老化

以下是算法机制与所读社区实现的比较；2Q、ARC、TinyLFU、S3-FIFO的**原始PDF全文未在本次解析**，具体变体以[来源索引](<cache_hot_cold_sources.md>)所列文献元数据、作者说明与源码证据为准。

| 策略 | 准入／晋升／淘汰 | 热度老化与元数据 | 对本题的价值／主要失败模式 |
|---|---|---|---|
| **LRU** | 通常demand miss入缓存，淘汰最久未使用项 | recency顺序，O(C)对象元数据；典型hash+链表 | 必要基线；层扫描/一次性预取污染，过去一次使用不等于未来复用 |
| **LFU／衰减LFU** | 按频率留存，平频再按recency | 精确计数可O(N)覆盖所有块；窗口/EWMA/减半使旧热项降温 | 对稳定热点直接；不衰减易锁死老热点，衰减过快又丢长期规律 |
| **双段SLRU** | 新项probation；真实hit升protected；protected溢出降到probation；优先淘汰冷段LRU | 两段有限容量隐式老化，O(C)索引/链表/段标志 | 最直观冷热解释基线；一次性流量被隔离，但protected比例需调，较远复用可能被过早淘汰 |
| **2Q** | 新项A1in FIFO；淘汰留下A1out ghost；ghost再请求是数据miss但入Am LRU | O(C+G)ID/队列；有限队列老化 | 避免把短期一次性访问当热；所查实现Ain resident hit不立即晋升，**不等于任意第二次hit升热** |
| **ARC** | T1/T2驻留，B1/B2 ghost反馈调recent目标p；选段后LRU淘汰 | 无独立LFU频率门；经典等尺寸定义驻留C、总目录≤2C | 自适应recency/repetition分配对照；ghost不是权重命中，预取触发ghost反馈会扭曲分区；byte-size扩展需说明 |
| **TinyLFU／W-TinyLFU** | sketch比较新候选与victim频率决定是否留存；W加入小LRU试用窗，主区常用SLRU | 全需求流近似频率，包含miss/拒绝对象；计数减半；队列O(C)+sketch | 重点研究抗一次性/误预取污染；短窗捕捉新热点；频率估计冲突、窗口太小或aging不当会漏突发热点 |
| **S3-FIFO** | 小FIFO S过滤冷对象，主FIFO M保留重复项，G为ghost；命中加小计数，不立即链表移动 | 出M时有剩余计数就减一重插，无则淘汰；O(C+G)元数据 | 低维护开销候选；压力驱动老化与窗口衰减不同，小S对复用间距敏感；ghost request仍是数据miss |

来源：[2Q PDF入口](https://www.vldb.org/conf/1994/P439.PDF)、[ARC官方页](https://www.usenix.org/conference/fast-03/arc-self-tuning-low-overhead-replacement-cache)、[TinyLFU](https://arxiv.org/abs/1512.00727)、[S3-FIFO作者页](https://pdl.cmu.edu/PDL-FTP/Storage/FIFOqueues-SOSP23_abs.shtml)、[libCacheSim](https://github.com/1a1a11a/libCacheSim)、[Caffeine](https://github.com/ben-manes/caffeine)。

### 5.1 工程上要记录“哪一个变体”

- libCacheSim所读SLRU默认**4段**，不是本报告建议先研究的双段SLRU；需要显式固定段数/比例。
- 所读S3FIFO默认S=.10、G=.90、晋升阈值2、插入freq=0，不要只写“第二次访问就晋升”；逻辑小位数计数不代表真实对象总元数据只有几bit。
- Caffeine的FrequencySketch是4-bit计数；容量、采样衰减、缓冲批处理与自适应window体现生产工程优化，但不应直接把Java并发实现搬入GPU热路径。
- libCacheSim适合独立trace回放与变体交叉检查，不提供本题所需完整异步GPU预取运行时。通用缓存论文的高命中/吞吐不能当作DejaVu加速证据。

### 5.2 准入拒绝不等于拒绝当前计算

TinyLFU等准入应回答“当前用完是否值得占未来容量”，不是“这个低频权重是否不算”。当前必需权重若被拒留，仍要经scratch/transient缓冲或串行块执行服务，之后释放。只有投机预取可以直接不做；不能为了缓存命中率好看跳过计算。

## 6. 本项目候选设计：历史缓存与预测预取解耦

以下是本报告的设计建议，不声称任何单篇论文已经证明该组合最优。

### 6.1 三种逻辑角色，而非必须三份重复数据

```text
独立校准先验 / 过去执行需求 ─→ 热度与recency ─→ probation / protected
                                              ↑ 实际消费反馈
跨层predictor ─→ block候选 ─→ ready/inflight去重 ─→ 有预算的STAGE
                                                      ↓ 完成事件
当前执行mask ─→ 整组需求检查 ─→ ready执行 / 高优先级缺失加载
```

- **protected/HOT**：反复有用的权重，默认可降级，不永久锁死；只将固定模型结构权重设为独立fixed区。
- **probation/RECENT**：新demand权重的短期试用区，提供上下文突发热点的机会。
- **STAGE**：尚未被当前执行需求确认的预测权重；有独立额度、过期时刻/目标层。被消费后转入历史策略的准入流程，不因“加载成功”直接升HOT。
- 同一block只维护一份有效GPU拷贝，可通过标志/队列转移实现角色变化；**分区是资格和预算，不是复制权重三次**。

### 6.2 首轮明确约定

1. **先固定per-layer预算和模型布局。** 预算按实际bytes，尾块按实际宽度；fixed权重、KV、predictor、算子scratch、staging/in-flight和元数据分别列账。总GPU约束不能只数cache存量。初版不同时引入跨层自适应预算。
2. **初始选双段SLRU。** 普通需求miss服务后进probation；已resident的真实执行需求命中可升protected；protected满降LRU至probation，由probation淘汰。单步需求是集合，先统一快照判命中再更新，禁止由Python set遍历顺序决定优劣；同step tie用明确稳定规则。
3. **另做频率准入消融。** 小模型先用精确过去W步块需求计数（含miss和被拒留项），不急于上sketch；W-TinyLFU是单独策略，不把简化的窗口计数比较冒称完整W-TinyLFU。候选与victim同分用固定规则，例如留住victim。
4. **预取只进STAGE，需求优先。** 最初固定`stage_ratio=0.10`，再扫0/.05/.10/.20；从总权重缓存额度中扣除，而不是额外送内存。剩余历史额度先probation:protected=20:80，再扫比例；这些是待检验实验起点，不是论文最优参数。
5. **纯预取不增加需求频率，不更新baseline LRU热度。** 加载完成仅更新ready；真实执行mask用到时才反馈。若执行mask本身来自predictor，反馈代表“执行需求”而非“oracle重要性”，应另报对oracle的有用覆盖，避免误称消除了所有预测自强化。
6. **初版预测排序用可解释规则。** 高优先级需求miss优先；投机项按目标层deadline、校准后的块需求概率、bytes做稳定排序；低置信或赶不上deadline可不投机。不得把原始predictor logit直接当已校准概率，也不能把neuron独立概率假设无说明地聚合成block概率。

### 6.3 状态与调度不变量

- block key至少区分模型/版本、layer、block、layout及dtype/量化格式；sequence变化不改变参数身份，但改变历史统计是否保留的规则。
- 状态分开记录`absent → reserved/inflight → ready → in_use`，加上prefetched/consumed/expired标志；submitted、已占槽、ghost命中都不能算ready hit。
- 同一块的重复预测/需求应合并；需求发现已有inflight时升级优先级并等待，不重复copy。
- 执行中块必须pin直至相关CUDA event完成；pin只是禁止淘汰，不等于永久热点。
- 每个step整组需求可见后，先保护该次需要的块，避免加载一半时淘汰另一半仍要用的块。
- 容量小于单步工作集时，必须说明stream/chunk与scratch的占用和执行顺序；不能悄悄超预算或跳过块。块本身大于cache预算时走transient/bypass，不强塞“至少一块”。
- 投机队列不能阻塞确定需求：以chunk边界重新选任务，已发出的copy不能假定可中途取消；取消未发出任务和到期淘汰要分开计。
- 加载/校验失败时清理reservation，保留明确错误或同步重试回退；不得把未写完buffer暴露给计算。误预取淘汰只释放只读权重，无需写回。

### 6.4 第二阶段才加入的收益模型

可探索的启发式是：

```text
expected_value(block)
  = p_use * expected_stall_saved
    - transfer/management_penalty
    - victim_opportunity_cost
```

按bytes或传输时间归一化后选择投机项；`expected_stall_saved`必须考虑queue wait、lead time、传输/同步以及已驻留状态。不是“概率高就预取”，也不是“延迟高就总值得预取”。各项需统一量纲、仅用过去测量/当前预测，不看未来oracle。先以简单deadline排序为对照，再判断成本模型是否值得开销。

### 6.5 两种错误必须隔离

- **预取漏报但执行需求仍包含该块**：同步加载或CPU等价执行回退，理论上不增加稀疏近似误差，只影响速度。
- **执行mask漏掉重要组件**：这是predictor/稀疏算法错误，cache无法补救；要测loss/PPL、coverage及必要的稀疏质量回退。

不能声称“miss fallback保证dense质量”，除非执行mask自身包含全部dense必需组件；目前oracle top-k本身也可能有近似误差。

## 7. 现有模拟器：研究前要明确的口径

以下均为静态阅读发现，**本次没有修代码或声称运行复现了问题**。

| 当前实现事实 | 研究/解释上的影响 |
|---|---|
| `hot_counts`只在warmup更新，warmup后装入固定热集；`hot_recent`热份额固定 | 可作为静态HOT基线，但不代表动态LFU、aging或HOT晋降；warmup冷启动与安装成本应单列 |
| 状态key为`(layer,stream)`，每个dataloader batch清空状态 | 当前是逐层、逐stream独立缓存，不是共享batch权重池或跨请求热集；batch变大不能直接推共享缓存收益 |
| `total.tokens`在每层每stream的`observe`均加1，`as_metrics`用它作分母 | 全局`*_bytes_per_token`实际按layer-stream-step访问机会平均，不是直接全模型一次decode token总量。全模型量需要按层求和并用真正token数归一化；不能拿当前全局列直接计算整模型带宽收益 |
| `resident_bytes_peak`取各状态单层峰值的max，而非全模型同时驻留总和 | `resident_ratio_actual`适合解释单层口径，不能证明整个模型满足GPU预算；临时需求加载/在途空间也未完整计入 |
| `loaded_neurons`按所有active_blocks展开，包括hit；再除requested top-k | 当前`overfetch_ratio`描述需求映射粒度膨胀，不是实际miss/prefetch传输字节放大；后续要另报真实搬运过取 |
| 热集/clip逻辑允许第一个块即使超预算也保留；LRU剩一块可停止淘汰 | 极小容量可能保留至少一块并超过预算；公平对比需严格容量或显式bypass，不可只报名义resident_ratio |
| LRU给同一次observe内所有块相同clock；需求是set | 它是step级recency，tie缺少有意义的块内访问顺序；新增策略应统一集合语义和稳定tie规则，避免顺序优势 |
| `estimated_stall`为需求字节/带宽+需求reads×固定延迟；不含实际预测流水、预取竞争 | 不是异步stall实测；该公式不包含热集安装传输耗时，不能用它证明prefetch已隐藏延迟 |
| dense teacher-forced oracle top-k需求、未接真实predictor，top-k可能含零值ties | 隔离策略误差有价值，但不能证明预取准确性、free-running质量或旧mask可直接复用 |

源码证据：[指标与分母](</home/yang/projects/swap/deja_vu_reproduce/experiments/decode_sparsity/run_weight_residency_sim.py#L185-L236>)、[状态与observe](</home/yang/projects/swap/deja_vu_reproduce/experiments/decode_sparsity/run_weight_residency_sim.py#L239-L326>)、[策略与容量处理](</home/yang/projects/swap/deja_vu_reproduce/experiments/decode_sparsity/run_weight_residency_sim.py#L328-L434>)、[映射与reset](</home/yang/projects/swap/deja_vu_reproduce/experiments/decode_sparsity/run_weight_residency_sim.py#L491-L552>)。

## 8. 后续实验设计与验收

本节是下一阶段实验建议，不是本次已完成的实验。

### 8.1 分阶段矩阵

| 阶段 | 固定项与对照 | 主要输出／通过条件 |
|---|---|---|
| A：需求表征 | 同一dense decode trace；原生nonzero/near-zero与top-k语义分开；wikitext validation主集、C4复核 | lag/reuse-distance、hot覆盖、窗口工作集和块过取；明确零值ties比例；所有在线统计仅使用过去 |
| B：oracle驻留回放 | hot/recent/hot_recent/LRU + SLRU + 衰减LFU；后加W-TinyLFU/S3FIFO/ARC；**同trace、同字节预算、无预测** | demand/byte hit、真实加载量、逐层/全模型统计；容量/集合顺序不变量通过；策略收益不混入mask变化 |
| C：预取协同模拟 | 在1–2种优选策略上对照no-prefetch、受约束oracle-lookahead、实际predictor；独立stage开关；controlled FP/FN作敏感性分析 | timely/useful prefetched bytes、late/unused bytes、queue delay、stall；实际predictor与oracle分开，不把合成误差当真实质量 |
| D：真实runtime | 实测带宽/请求粒度，异步copy事件、稀疏kernel与同质量dense/sparse对照 | 冷启动/steady-state TPOT与p50/p95、TTFT、峰值显存及CPU调度耗时；同mask开关cache输出应数值对齐，稀疏对dense另测loss/PPL |

**初轮参数而非全笛卡尔爆炸：** 先OPT-125m/350m验证回放正确性，再1.3B/6.7B确认大模型分布；keep可先0.1/0.2/0.3（只有通过质量门槛者进入性能比较）；block neurons=1/8/32/128；resident ratio=.1/.2/.3/.5。先固定一个可用keep扫容量/块，再在胜出点扫窗口，最后才加预取距离1/2/4层。

热度窗口先4/16/64 token作敏感性分析；短decode不支持的窗口应跳过或注明warmup未稳态。参数用独立train/calibration数据选择，不依据validation未来窗口调在线决策。报告排除warmup的steady-state及含初始化的总成本两套结果。

### 8.2 指标应明确定义

- **demand hit**：需求时已ready的请求块数/请求块数；**byte hit**：相应需求权重字节加权，尾块不能按等大计。
- **流量**：需求加载+全部投机加载+初始化；分别记有效、未消费投机、重复/过期及block overfetch。不只用miss字节推算。
- **timely useful prefetch**：确被需求消费且deadline前ready的预取字节。同时报它占全部预取字节和占需求缺失字节的比例，避免一个名称两个分母。
- **late prefetch**：需求时尚在途，报剩余等待；不得把完整搬运时长再重复算一遍。**pollution**可先用prefetch off/on对照的额外demand misses/bytes，而非凭频率下降推断。
- **时间**：预测、CPU队列/管理、传输、同步、kernel、关键路径stall、端到端TPOT分开；并发区间不能简单相加。物理带宽与有效带宽、GB/s与GiB/s明确区分。
- **质量**：oracle sparse相对dense的loss/PPL、predictor sparse相对oracle/dense、重要性coverage；cache开关本身应在同执行mask下保持结果数值对齐。

### 8.3 必须覆盖的失败模式

1. 容量0/小于一块/等于一块、尾块不满、单步工作集大于容量、全部pin时不能无限等待。
2. 全热/均匀随机/纯扫描/交替热点/短突发/长间隔重用，检验晋升、老化与抗污染机制是否如预期。
3. 预取全对但太晚、全错、重复预测、已有inflight、目标层过期、需求抢占；STAGE=0应退化为无投机。
4. warmup=0或很短、长decode热点迁移、序列/任务切换；分别测重置与跨请求保留，避免只选有利状态边界。
5. 同token需求排列置换结果一致；对照ghost命中仍算miss；读失败不产生ready；执行块不可被淘汰。
6. 评估teacher-forced与free-running的区别，真实稀疏执行可能改变后续需求分布，dense oracle trace只是一种隔离实验。

### 8.4 离线理想参考的边界

可加等尺寸、单对象顺序访问的Belady/MIN作为未来可知参考；但本题是集合需求、块可能大小不等且有prefetch/时间约束，简单“最远未来淘汰”不自动成为该问题最优解。应固定序列化/块尺寸假设并标注**离线参考，非在线可部署策略**。有容量与带宽约束的oracle-lookahead也必须计首载、队列和buffer，不能给oracle无限资源。

## 9. 项目阅读与实现借鉴优先级

| 参考 | 首先阅读/借鉴什么 | 暂不依赖什么 |
|---|---|---|
| [DynamicInfer论文](https://proceedings.iclr.cc/paper_files/paper/2026/file/0b9762d1f15c68057275fa18d384c1a8-Paper-Conference.pdf) | §4.3及E.3：历史/当前联合、通信窗口约束 | 官方代码本次未核验；不直接复用其质量阈值结论 |
| [NeuroPrefetcher](https://github.com/nobeldhar/NeuroPrefetcher) | 差分集合、neuron-major布局、dense-prefix掩蔽；源码v1/v2区别 | 不作buffer正确性oracle；可变active count/slot映射应另测，不直接迁其Mistral硬编码 |
| [ProMoE](https://github.com/promoe-opensource/promoe) | ready/inflight/in-use、precise优先、chunk切换 | 不默认采用prefetch也touch LRU的策略 |
| [Caffeine](https://github.com/ben-manes/caffeine) | W-TinyLFU准入、FrequencySketch aging、window适应 | 不引入Java并发缓存作为运行时依赖 |
| [libCacheSim](https://github.com/1a1a11a/libCacheSim) | 独立trace replay与策略变体核对 | 不假定默认参数等于论文，不把模拟元数据费当真实内存 |
| [PowerInfer](https://github.com/Tiiny-AI/PowerInfer) / [Fiddler](https://github.com/efeslab/fiddler) | 静态热点放置与CPU算/搬权重成本分界 | 不预设当前公开代码完整支持论文OPT/新版全部优化 |
| [MoE-Infinity](https://github.com/EfficientMoE/MoE-Infinity) | 请求局部性和层距离优先级 | 不先上大规模历史匹配器；开源行为与论文分别核验 |
| [Mira论文](https://arxiv.org/html/2609.38090v1) | HOT/STAGE隔离、bounded rebalance、过期/去重 | 未核验官方代码；不将预印本所有收益单独归因缓存 |

## 10. 最终建议

把下一步研究问题收敛为：

> **在固定稀疏质量与总字节预算下，需求驱动的动态冷热准入能否减少差分权重搬运；在此基础上，具有独立STAGE预算和deadline的DejaVu lookahead，能否降低真实阻塞，而不以误预取污染抵消收益？**

优先顺序是**校准统计 → oracle trace上的SLRU/衰减频率基线 → W-TinyLFU/S3-FIFO对照 → 预测STAGE与调度 → 端到端验证**。不建议仅据lag overlap选一个固定recent窗口，也不建议直接把全窗口频率最高的组件当作在线已知热集。
