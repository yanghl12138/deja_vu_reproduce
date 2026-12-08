# OPT factorial 最小性能优化契约（execution-opt-v1）

## 1. 状态、依据与不变量

本规格仅批准下述四个局部的最小实验接口优化及其验证设计，**不是优化实现、加速结论、资源admission或长跑授权**。任务中的用户选择是先诊断、优先优化不改数学的实现，保留完整矩阵/步数/精度；未接受原约206天预算。

数学依据仍为原样保留的[冻结协议](<opt_predictor_factorial_protocol.md>)，`protocol_id=opt-predictor-factorial-v1`；新增执行规格标识`execution_profile_id=opt-predictor-factorial-execution-opt-v1`。本规格不覆盖原协议的科学定义；若发现冲突，先停止并送审，不静默变更原文。

必须保持：

- 288主+192扩展=**480全层配置、11040单层配置、1920 best/last×评估域任务**，四模型全部层、WikiText/C4、64/256/1024×256、三个配对种子、k=.3主矩阵及n256的k=.1/.5扩展；attention dense、same-layer MLP。
- 每单层4096次成功AdamW更新、effective512、**micro128**（依次四个micro）、rank1000、原lr/wd/betas/eps；FP32预测器/梯度/AdamW，LM非量化FP16，原生FP16特征/importance缓存。TF32关闭，不使用AMP、BF16、量化、fused/替换优化器或编译器融合。
- 原train-only类别统计、p cap100、w cap10、四组公式、stable argsort及精确ties/half-even、原采样CPU Generator/每步索引顺序、初值/配对流不变。
- 独立valid128、**32次完整valid**、全部原持久化字段及128/512/2048/4096学习点，coverage的FP64分子/分母聚合、零数/null、更早step tie、各层各k独立best、完整last/恢复状态不变；最终eval不参与选模。
- 默认非opt-in旧CLI及旧指标意义不改；仅新执行profile启用优化。原子no-clobber发布、完整读回/fsync/hash、两个操作恢复槽、不可变失败/transition证据不弱化。

**明确不做**：micro512/其他micro调整、删valid或日志、改top-k算法/噪声/近似选择、异步保存、跨层/跨模型缓存、A跨k训练轨迹或checkpoint复用、跨配置dense/oracle调度复用、压缩/迁移/删除历史payload。即使A梯度不依k，本轮仍按480清单分别训练并独立按各k验证选模。

## 2. 诊断依据，不把代理估计当收益

- [t17静态诊断](<../outputs/opt_predictor_factorial/performance_diagnosis/t17_attempt1_bcc31af3/report.md>)指出逐token索引/单shard mmap反复open、同micro重复targets/weights、真实bank每hook重建，以及无全局失败残留上界；其15个候选**不是全部获准实施**。
- [t18 attempt2诊断](<../outputs/opt_predictor_factorial/performance_diagnosis/attempt2/diagnosis.md>)实际测125M/6.7B、A/D×micro128/512、16个effective512更新+完整valid128。这里固定micro128，仅取热点证据，不应用512的速度结果。
- t18原生产`evaluate_config/CheckpointBank`两valid块三前向+指标/写盘约2.327/14.435秒；endpoint eval外推79.4/492.7小时，说明t6常驻随机bank代理37小时不能代表生产。t18中心约4018.95小时、宽界3219–4864小时仍含中间模型/B/C插值，不是优化后预算或准入。
- [t16磁盘审计](<../outputs/opt_predictor_factorial/admission_audit/t16_attempt1/report.md>)显示2.055TB名义最终payload加每单层两份失败last-stage规划3.082TB已超当时4.014TB free；OOM重试次数不约束所有finalization中断历史。采用cap+安全停机，不靠清理历史消除缺口。
- 新规格的所有缓存容量、cap、预留量与性能外推都须新代码下实测；不能以本文件签发`resource_calibration=pass`。

## 3. 实现前旧基线快照与新身份

已在实现前独立捕获[只读基线快照](<../outputs/performance_optimization/t19_attempt1/baseline_61426760/snapshot_manifest.json>)：

| 对象 | 固定身份 |
| --- | --- |
| 旧审核code_fingerprint | `61426760c40a42e8e77b777deb95415ad27a5a3bcfd6dc88311fbae78e852486` |
| 原数学协议SHA256 | `52aad6178a292a34dfd80fb10f33f1e613f10fac450d0ea0f17b943859145be3` |
| snapshot_manifest SHA256 | `30e7939f8e825e391cf06b2b21b93d327bdf6494dc3a80d47e5cc394ffc08713` |
| 内容 | 28份源码/依赖锁副本、14份配置/旧审计/诊断证据副本，逐文件长度及SHA |

副本为独立文件而非源硬链接；文件0444、目录0555，哈希为权威校验，不声称chmod抵抗特权修改。无权重/数据大payload复制；原冻结数据、模型hash及依赖锁保留。隔离子进程从snapshot tree导入旧模块，`ROOT`指向副本，实际code_fingerprint仍为旧值；测试用`python -B`、同一锁定环境和独立输出目录，不在只读tree里生成产物。旧代码需要git环境信息时引用manifest中的原环境记录，不创建伪造git历史。

新实现必须：

1. 新code hash覆盖本执行规格、优化/资源控制实现和实际入口；新增`execution_profile_id`、backend、policy hash、验证/校准/admission identity。不能向旧清单“补写”新hash，不能篡改旧snapshot、t1、旧run/checkpoint/admission。
2. 新run根与attempt排他新建；科学config语义及480清单保持，但execution identity不同。旧pool只可按原hash只读复用；新feature缓存即使数值相同也须新执行identity/校验记录，不覆盖旧cache目录。
3. 旧checkpoint仅作离线对照，不跨代码直接生产resume；新代码的恢复要求同code/profile/backend/政策/数据身份。经测试的backend切换也需显式记录和复核，不用换hash绕过旧resume guard。
4. 对照快照永久保留；之后的验证报告同时记录baseline_manifest SHA、新code/spec/test hash、设备/软件/随机状态及逐项误差，不能以新代码再次生成“旧基线”。

## 4. 四个获准局部

### O1：LM卸载后单层只读原生FP16缓存

- 缓存对象键至少含`model_hash, tokenizer_hash, corpus, layer, train/valid pool_hash, layer_manifest_hash, storage_dtype, backend`；完整hash、维度、block/token/source对齐、非有限及非负检查后才发布已验证只读对象。对象在同层多个配置间复用，不能共享可变subset/sampler状态或train统计至valid。
- 首选device backend：LM确实卸载并释放其GPU引用后，按原block/token顺序分片装入**当前层**train1024+valid128的原生FP16 x/a；不建立全层FP32副本、整层labels或整层weights。其纯payload约2.109/2.813/5.625/11.25GiB（125M/350M/1.3B/6.7B），不是总显存证明。
- 原CPU sampler产生同一逻辑索引，subset view保持同一映射；GPU gather后仅当前micro128转FP32。四micro的detached中间量可按O2有界保留，但不能把GEMM/BCE合成micro512。重复/乱序索引须逐行还原原dst顺序。
- 设备装载前按已校准workspace预算检查22GiB allocated/reserved安全线及至少2GiB设备余量；两约束取更严格者。装载失败只能在消耗sampler/update之前释放**可重建设备副本**，显式选择mmap并记原因；不得静默CUDA→CPU训练回退或改micro/精度。
- fallback为明确有界的只读mmap backend：至多8个shard pair、16个FP16数组映射，映射payload总量≤128MiB；当前单片大于上限则拒绝该布局并送审，不整体转FP32。gather输出仍为micro128，训练数学仍在原GPU。不得无界LRU/全层CPU FP32常驻。
- 完整内容hash只可在同一已验证会话内复用：装载前后fstat稳定，记录dev/ino/size/mtime_ns/ctime_ns及manifest SHA；只读持有对象/FD，不给调用者原地修改接口。每配置进入/退出重核绑定的路径/元数据；mmap每次使用前核验当前shard绑定。发现替换/截断/变化直接拒绝，不“刷新hash”继续旧run。进程重启重新完整校验，不持久化一个布尔“verified”跳过验证。
- 层切换、准备重新加载LM或进入eval前，先释放GPU train/valid缓存及临时y/w。eval bank不与11.25GiB训练缓存共驻。backend/内存选择只看资源，不看任何质量结果。

### O2：同micro oracle/labels/weights复用，不改变归约和反传

- 一份同micro的FP32 importance生成一次同k的stable oracle，派生原bool mask、FP32 labels、FP32 mean/weights，detached只读复用给目标/诊断/机制；不能把nonzero标签与oracle-topk评估目标混用。
- C/D仍先按原顺序访问micro0/1/2/3，各自做原`w.double().sum()`并转Python float，再按原顺序相加得到**一个有效batch分母**；后续按相同micro顺序执行原FP32 numerator、`num / 原Python-float分母`及立即backward。不能把分母换成一个512归约、GPU scalar或平均micro均值，也不能先积未归一化gradient再统一缩放。
- 可保留同一个effective512内四份detached x/a/y/w/oracle以免第二次fetch/sort；最多一个effective batch，不跨step/k/config缓存。只保留一份micro的autograd graph并逐micro释放；6.7B此detached工作集需逐tensor计量并纳入峰值。
- A/B保持原元素数分母。train统计继续只用实际train subset，按原micro128扫描与归约顺序；只准复用同micro内部中间量，本轮不新增跨配置统计缓存。
- valid保留原**FP32 pointwise BCE → FP64 weights乘法及归约**、原遍历/累加顺序、全部128块和256个micro；不能拿training FP32 numerator替代。oracle/predictor mask及zero计数含义不变。
- 所有32次节点的原train/valid字段、权重统计和规定学习点完整保留；公开`effective_update`返回字段亦不删。本轮只消除重复计算，不引入“非节点不算诊断”的新API。有限性/负值守卫可复用已检查不可变输入，但仍须optimizer.step前检查gradient、之后检查参数；不得延迟几步才发现NaN。
- 稳定选择仍调用原稳定算法；不另写kth阈值算法、排序噪声、CPU替代GPU归约或新kernel。

### O3：真实CheckpointBank的FP32配置缓存与当前块指标复用

- bank会话键含`model/config_id/k/kind/全部层产品SHA/feature_source/code/profile/pool及dtype`。构造时完整核验status/products/checkpoint元数据、全部层与模型/tokenizer/source identity；在首个mask前完成，不仅缓存一个路径名。
- 每配置bank复用**真实产品**FP32 predictor，默认全层设备常驻；纯参数约0.172/0.458/0.916/2.441GiB。显存不够可采用已实测、显式记录的有界FP32 CPU权重缓存+单层GPU buffer；不得量化参数、把AdamW搬到GPU或用随机bank替代。buffer加载不得改变原两线性层的布局、FP32算子或mask。
- 不再每hook读盘、随机初始化并搬权重。eval/cache构造及运行使用隔离或保存/恢复的Python、NumPy、torch CPU/CUDA RNG，不能扰动训练init/sampler/恢复流；旧bank每hook创建随后被覆盖的随机权重所消耗的**无用eval initializer RNG**是唯一已识别、经captain明确确认不要求复演的非科学副作用差异，必须单独记录。训练初始化、sampler、成功更新和resume的Python/NumPy/torch CPU/CUDA RNG旧新仍须exact，豁免不扩展到训练或mask随机性。LM必须eval、无dropout/采样；任何新随机性显式暴露并阻断本规格默认准入。测试重复eval、cache命中/未命中/淘汰之后的新训练初值和样本序列，证明与未执行eval的新实现控制组一致；与旧版科学训练流对照时明确隔离旧无用eval RNG副作用。
- 会话内模型权重和训练checkpoint只读绑定；每eval job及bank复用边界检查身份/文件fstat，退出做全产品hash核验。替换/截断/代码变化拒绝继续或发布completed；若校验失败，保留本attempt为失败，不能把已写块重标成功。会话跨配置/不同k/kind不得误命中缓存。
- hook仍使用**当前稀疏forward feature在线预测**，原pre/post-LN source不变；dense teacher-forced分类与真实rollout分列。不能预录dense predictor mask或跨bank复用mask。
- 仅当前块复用dense logits的原FP32 log_softmax、argmax/NLL及需要的FP64中间值；oracle/predictor各自仍按原FP32 log_softmax→原FP64差/乘/归约。dense恒等统计仍三路径schema齐全；不转成GPU softmax或改归约dtype/线程布局求速度。
- 保留每块flush、逐块逐层原分子/计数/来源簇与最终聚合/hash。工作区限定当前一块，最多一个dense及当前sparse指标工作集；不缓存512块大词表FP64数组。本轮不改异步I/O或增大flush窗口。

### O4：全局物理预算控制与成功update边界安全暂停

#### 4.1 作用域与互斥分类

“全局”指一个新campaign的480配置、全部子attempt、恢复、失败归档与关联输出根，不是每方法/每进程重新计数；根列表与唯一资源owner在run manifest冻结。已有旧campaign/诊断/基线只读保留，其占用已反映在同filesystem实际free中，不伪装成新campaign可回收空间。新attempt不得重置分类账或逃到未登记目录。

按`(st_dev,st_ino)`唯一计`st_blocks×512`（含目录/预分配），记录path集合、nlink、引用图；成功stage+final硬链接只算一次。跨filesystem分别预算，不能用另一卷的free抵销本卷写入。inode也按唯一对象计，不把每个路径当一个新inode。

每个对象只能属于一类，优先级S→R→A→O→F→M，reserve E单列：

| 类 | 精确定义与保留规则 |
| --- | --- |
| S：成功产品 | 仅已核验提交的best/last checkpoint二进制及其stage同inode；不能删除。完整last含AdamW/RNG/sampler，不按两份权重预算。已完成eval的JSONL/summary仍属M，不转S逃避日志cap。 |
| R：活跃恢复/暂存 | 唯一当前运行或安全暂停job的live pointer所指checkpoint、上一完整恢复槽、下一恢复暂存及尚未完成发布的当前二进制事务；pointer/状态JSON本身属M。引用仍存时绝不作为垃圾。成功新点提交后仅按原两槽生命周期处理冗余操作槽。 |
| A：活跃raw | 唯一当前model/corpus/layer的train+valid原生FP16 raw及当前collect临时写入；转下层前只有满足原prune全部引用条件才可清理。 |
| O：孤儿raw | 当前层之外不能按原prune规则清理的raw、失败/部分collect的npy与其原始raw归档；有引用也计入O，不因此获准删除。所有attempt累加。 |
| F：失败残留 | 非S/R/A/O的失败/部分/孤儿checkpoint-stage、未完成旧job的恢复payload、未知二进制暂存。未知payload从严计F；不能以改后缀或标失败删掉。 |
| M：日志/元数据 | 其余JSON/JSONL/text、manifest、transition、intent/verified/published、账本与目录分配；保留失败/原始溯源。含eval JSONL，不只train日志。 |
| E：应急容量 | 专用实际预分配操作reserve及其小型控制日志；不是历史产品，不参与cap挪用。仅按下述应急流程释放容量。 |

同inode若含受保护引用，以较高优先级整inode归类；不能为减少F/O而伪造S/R引用。F/O向S/R的重新分类必须有真实提交/恢复引用和可审计事件。所有唯一恢复字节一直受保护，即使计F/O或cap耗尽也不删除。

#### 4.2 固定cap与门槛（GiB=2^30 bytes）

| 预算 | 固定值 | 达到/即将超额时 |
| --- | ---: | --- |
| 全局F失败残留cap | 256GiB = 274877906944 B | 不启动可能产生超额残留的新事务，安全暂停整个campaign |
| 全局O孤儿raw cap | 64GiB = 68719476736 B | 不能推进新层制造更多孤儿，安全暂停 |
| 全局M日志/元数据cap | 128GiB = 137438953472 B | 预留暂停记录后停止，不丢日志继续跑 |
| E应急reserve | 64GiB = 68719476736 B | 真正预分配、核验物理块，不接受稀疏文件；被使用即须暂停，补足并审核后才可恢复 |

cap是安全暂停边界，**不是保证所有480必能完成的承诺**；不允许压缩/删除失败来使计数回落。达到cap不代表该配置可跳过，必须停止campaign并向captain报告。

新资源manifest还必须冻结经测量的：`B_final_upper`（480完整S，含序列化/RNG/sampler/history）、`A_peak_bound`、`R_peak_bound`、每写入事务`delta_bytes/inodes_max`及失败后F/O最坏增量、目录/文件系统分配裕量、inode完整预算。名义S=2054553600000 B只作下界参考，不能直接当upper；所有bound在实测/审计前为未准入。

E预分配后，常规写入前须同时满足：

```text
F_used + F_reserved_for_possible_failure <= F_cap
O_used + O_reserved_for_possible_orphan  <= O_cap
M_used + M_next_and_pause_record         <= M_cap

H = max(0, B_final_upper - S_committed_allocated)
  + max(0, F_cap - F_used) + max(0, O_cap - O_used)
  + max(0, M_cap - M_used) + A_peak_bound + R_peak_bound
  + delta_next_transaction_max
filesystem_f_bavail_bytes >= H
free_inodes >= frozen_inode_headroom_including_next_and_emergency
E_physically_available >= 64 GiB
```

此式故意另留下一事务工作区与A/R完整峰值，即使部分已分配亦保守重复预留；不得实现时暗减这些项。E已真实预分配，不能再把E当可用于正常S写入的free；在预分配之前还要额外满足`free_before >= H + E`。下一写入包括恢复槽临时、读回/发布相关文件、目录及日志，不只模型tensor长度。失败后分类迁移的最坏增量在事务开始前占用cap reservation，不能写完才说cap已满。

#### 4.3 检查节点、账本与停止状态

- 全树只读census在进程启动/显式resume、每配置/每层及每eval job切换、任何异常/中断恢复后执行，重建引用图与物理分类；不得只信上次JSON计数。
- 单一owner维护原子reservation/增量账本；每次collect shard、恢复快照暂存、best/last stage、final pointer/status、raw prune、eval块flush、transition/log写入**之前及之后**检查实际free/inode、分类与reservation。任何新文件/rename/link/unlink必须记账；未知变化从严暂停重新census。以顶层复合写事务一次预留全部内部临时/目录/日志增量，内部子写继承该reservation、不重复扣额；账本/intent自身使用同一事务预留的有界M控制开销，不能递归触发自己的空间guard。输出root traversal用lstat，不跟随逃逸symlink；异常路径绑定直接拒绝。
- 每次effective update开始前及成功返回（含finite参数检查）后检查资源停止标志；另每≤1秒监测同卷free/inodes。监测线程只告警，不写checkpoint、不修改模型、不推进sampler；不得异步保存。
- 本owner的写入投影超过cap、实际free不足、inode不足、外部写入导致水位低、账本不一致，均置全局stop。外部进程竞态不能以检查保证绝无ENOSPC，因此必须有下面的应急路径；实际超过bound记`safety_bound_breached`并停止，不删证据回填为合规。
- 正常资源stop在成功update s边界同步生成完整CPU恢复状态并沿原原子路径提交，写`resource_paused`和原因/census/last_successful_step/last_durable_step；确认指针与hash后释放设备缓存和GPU锁，不继续下一个配置。未开始或未成功的update不计数。
- 若在update内部异常或无法确定optimizer.step是否完整成功，不把内存视为新恢复点；只承认既有完整pointer c，记录可能未持久化区间并按原失败/审计语义处理，不能伪造s或completed。
- `resource_paused`不算completed，也不是数值失败；cfg清单保持全部480。暂停本身不消耗两次OOM重试额度、不选新seed、不更改budget。必须显式resume，重新census及预检，验证code/profile/policy/data/optimizer/sampler/RNG/hash相同，恢复到实际durable step。

#### 4.4 ENOSPC/EIO与应急恢复

- E含至少1MiB预分配、只追加且有界的应急控制日志，其余为可释放操作spare；建立时核验实际物理分配及fd，记录owner/extent/预算。不把reserve路径与任何历史产品/有效恢复引用混用。
- ENOSPC后立即停普通写入；保留原完整pointer和所有失败临时/历史stage。在控制日志记录发生位置及成功/持久化step，最多一次同步应急提交尝试：只释放所需操作spare、不超过E可用量，为当前成功update完整state和暂停元数据腾空间，仍须读回/hash/fsync后才移动pointer。**释放操作reserve不是删除历史证据**。
- E一旦被消耗，不得继续正常训练；账本记reserve_consumed并要求补足及人工审核后显式resume。不能为了继续推进第二次耗尽reserve或循环重试直到覆盖证据。
- 应急提交也失败（ENOSPC/EIO/kill）时，新partial仍保留，旧pointer不变；只报告旧durable c，不能宣称已保存内存s。控制日志不可写时输出stderr/非零退出，恢复后按文件/指针实况审计，不补造成功事件。EIO属于需审核故障，不按普通OOM自动继续。
- 只有原已批准的可重建raw prune和冗余操作恢复槽轮替可以继续使用其原安全规则；本优化不扩大删除范围。恢复所需的唯一参数/AdamW/RNG、baseline、来源、失败历史、已发布产品均不得删或压缩。

## 5. 先验等价性验收与固定容差

### 5.1 对照方法和字段

旧snapshot与新实现通过**不同子进程/模块根**运行，同Python/torch/CUDA/设备、CPU线程数、确定性设置、相同micro128/输入/参数初值/索引。禁止在同模块全局名下混导入，禁止修改旧helper以使测试通过。逐个优化开关及最终组合分别测试，device-cache和mmap新后端分别与旧路径对照。

必须比较：FP16原始bytes、gather后x/a、oracle/labels/weights、P/Q/p、各micro分子与原顺序的总分母、梯度、一次AdamW参数/两moments/step、短轨迹每步参数、sampler排列/位置/全部训练RNG、32次valid原字段/zero计数、best step/metric/state及last、全层teacher-forced和在线logits/mask、逐块NLL/KL/MSE/top1原始分子/计数、summary/来源bootstrap输入。

逐值比较只排除白名单的执行元数据：新旧code/profile/run/路径/backend/policy/资源账本/耗时。科学config、模型/池/token顺序hash、初始化hash、样本流hash、状态tensor、指标不因路径不同而豁免。eval无用initializer RNG差异按O3明确记录，训练RNG不豁免。

### 5.2 exact优先，数值上限不得事后放宽

- 原FP16 bytes、索引/来源、所有stable mask/labels、P/Q、cap命中、zero/null、步数、sample hash、sampler及训练RNG必须**exact**；有mask差异即失败，不可用allclose豁免ties或best选择。
- 同micro/同设备且只消重/搬运时，所有浮点值、梯度、AdamW短轨迹与valid/闭环默认要求bitwise exact。
- 若同设备两个数据后端确有不可避免的FP32 kernel路径差异，必须先报告具体算子/位置与最大abs/rel误差、说明无数学改动；**独立审核批准后**方可使用下列预设上限，不能自行“落在容差内”就过门禁：FP32 logits/loss/参数`atol=1e-6, rtol=1e-5`；gradient/AdamW一阶moment`atol=1e-7, rtol=1e-5`；二阶moment`atol=1e-10, rtol=1e-5`。分母/权重/FP64指标因本轮要求原归约顺序应exact；若仅最终展示计算的舍入，最多`atol=1e-12, rtol=1e-12`并记录原因。
- 无论浮点模式，best step、stable mask、zero/null、full-layer完整性必须相同；不允许微差改变选模后仍称完全等价。CPU训练与GPU训练不是可互换baseline；CPU只作自身前后对照和公式验证。
- **新代码自身不中断与中断/resume必须bitwise exact**，不能用上述容差掩盖恢复偏移。全保留仍按原协议exact优先/独立批准容差门槛，不放宽原数值准入。

### 5.3 必做测试矩阵

| 层级 | 固定验收 |
| --- | --- |
| 数据/缓存 | 全4模型h/d形状；train64/256/1024和valid128；跨shard、重复/乱序索引、非连续subset；两个backend逐值exact；LRU/设备cache内存界；同名替换/截断/错hash/错source、只读mutation拒绝；切层/LM重载前GPUcache确已释放 |
| 目标与更新 | A/B/C/D×k=.1/.3/.5；全零/全正/稀少正例/相邻非并列/大量ties/cap边界；effective512分成4×128；逐micro中间量/分母/梯度/一次AdamW对照；验证保留FP64乘法归约；NaN不产生错误update |
| 轨迹/选模/恢复 | CPU tiny四方法至少4096更新、32 valid，每步或有hash可复核的tensor状态；新旧同种子短轨迹；GPU四模型代表层各方法至少128成功步及完整valid128、n64/256/1024缓存读取覆盖；零valid、较早tie、各k独立best；step2053中断恢复及backend身份变化拒绝 |
| Bank/指标 | 全4模型两种OPT LN source按实际配置；真实产品best/last，k=.1/.3/.5/1；缓存命中/切换/损坏/不同config-kind防混用；当前稀疏feature闭环不变，dense中间量复用逐块统计exact；eval构造不扰动训练RNG |
| 资源故障 | F/O/M投影分别在cap−1/cap/cap+1边界、重复attempt不重置、hardlink共享成功inode、失败stage独立inode、保护引用优先级、外部写盘/低inode、未知文件、两个owner竞争/锁失败、账本中断后census重建 |
| 耐久性 | 保留现有33测试及R001/R002/真实SIGKILL回归；新增ENOSPC于collect/restore-slot/stage/final-pointer/log节点、应急reserve不足/EIO/日志写失败、cap在梯度进行中告警；停在成功或明确旧durable边界；参数/optimizer/sampler/RNG恢复exact且所有历史SHA不变 |

资源测试以小配额/注入模拟cap，不在宿主真实写满磁盘；无需分配64GiB做每个CPU单测，但真实GPU再校准/资源准入前必须验证实际reserve物理分配与应急路径。不得以mock-only空间检查代替最后生产验收。

## 6. 再校准与放行顺序

1. 最小实现四局部并记录changed paths；不得顺手加入t17其他候选。独立CPU验证→独立代码review，审查本规格及旧snapshot，不由实现者自审。
2. 唯一GPU runner在新code/profile下对**四模型**重新做全层k=1真实hook正确性；代表层A/B/C/D、k主与边界、n64/256/1024、micro128生产路径端到端实测。device cache最坏train1024+valid128与更新/验证/保存并发峰值必须覆盖；显式fallback也独立验证/测量。
3. eval必须真实CheckpointBank及实际best/last产品，包含初载/缓存命中、online前向、D2H、原CPU指标、逐块JSONL/flush/hash和进程树RSS；不能换随机常驻bank。可先用valid块作性能校准，仍不读最终集质量选设置。
4. 分别记录冷/热状态、重复次数/中位数与范围、互斥wall桶与CUDA events，训练/验证/保存/生产eval各自GPU allocated/reserved与RSS持续采样，实际临时物理块/inode高水位、失败stage/reserve，不能把嵌套timer相加。两阶段采集重建、完整1920评估、32恢复提交、控制器/日志/校验/重试均计成本。
5. 给出480完整campaign的新时间/空间中心和不确定范围，不只一个D/n256点×全部、不承诺内核候选收益。所有资源数字实测后由独立审计形成非零门槛；新预算必须再次交用户明确确认，之后才能签新admission。
6. 旧t6/t18成本及所有失败历史原样保留。当前正式矩阵不得启动；若仍不满足用户时间预算、cap/峰值或等价性，报告未达标，不继续缩矩阵/步数/精度制造成功。

## 7. t20经captain确认的耐久性边界勘误（追加，不重写原条款）

本节对应t20 acceptance的显式修订，澄清§4.4在不可恢复文件系统错误下不能由软件保证的物理状态；不降低任何数学、预算或证据保留要求。原188行SHA256为`6fc7871fe71b8fc9fe3a10c00e82401e619346730ad2d636e57d58852c3c8946`，独立只读副本保留于[原t19规格](<../outputs/performance_optimization/t20_attempt1_90756142/optimization_spec_t19_original.md>)，原61426760基线与t19 snapshot不改。

- 提交点前（包括完整payload写入/校验及pointer rename之前）失败：旧pointer必须保持原字节/hash，新partial/完整暂存及原恢复payload全部保留，不能声称新step已durable。
- pointer rename已成功、随后目录fsync失败/EIO：明确状态`commit_durability_unknown`并非零停机；不能保证实际可见名字仍为旧pointer，也不能伪报已回退或新step已持久化/completed。保留旧pointer字节/hash、旧新完整恢复payload、预提交/rename/错误证据。该故障不按普通OOM自动继续。
- 恢复在新进程中按实际可见pointer、状态内容SHA和预提交证据审计；旧/新候选均保留，只有实际可核验完整且与同code/profile/policy/data一致的点可作为恢复点，缺失/冲突交审核。曾出现durability_unknown须独立审核确认后显式resume，不能自动补写“当时成功”。
- 已完成目录fsync且提交可确认后的中断：沿t15已提交语义处理，保留已确认提交及全部历史，不能因后续日志失败伪称提交回退。
- CPU故障注入与后续独立t21/t22须分别覆盖rename前、rename后fsync前/失败、以及已确认提交后边界。EIO或应急控制日志不可写仍stderr/非零，不能用mock成功替代实际生产验收。

## 8. 用户批准的 experiment-first 恢复修订（2026-11-04）

用户要求以实验验证而非完善工程软件为目标，并批准恢复计划、要求实施。修订仅适用于新 `opt-predictor-factorial-experiment-v1`，不回填旧审核为pass，不更改上述旧profile契约或旧失败证据。科学协议、完整480/11040/1920矩阵、4096/effective512/micro128、FP32、32次完整valid、在线mask、来源隔离、逐块指标、初始化和随机流均不变。

- 用户批准的取舍 → 避免空间治理/自动恢复成本继续阻断实验 → 新profile不要求O4分类账、外部变更取证、64GiB预分配或旧审批JSON；替代为独占锁、批次预算与下一写入空间预检、阶段资源检查、遇错停止、人工核验；旧系统保留但不继续扩建。责任人为本会话协调者，长跑预算仍由用户确认。
- 保留O1–O3及原子保存/完整AdamW、sampler、RNG恢复。普通resume仅用于身份一致的正常中断；OOM、正确性/数据失败、I/O故障和未知耐久性状态停止且不可普通resume。低空间在写前停止，只承认最近已确认恢复点，不承诺保存尚未提交的内存状态。
- 已知旧completed复核旁路通过新profile的失败状态禁止自动恢复规避；旧FAIL仍为FAIL，不宣称旧缺陷被修复。失败后另开合法运行需先分析影响和代价，不新增通用解锁接口。
- 新plan须列出全部480配置；批次选择只影响执行顺序和集合，未选配置仍pending，批次结束不等于全实验完成。只按已验证引用规则清理可重建raw，保护已开始但未完成的其他批次。
- 有限GPU筛查与校准合计上限4小时、新增产物100GiB；筛查上限90分钟。短测独立目录、标为diagnostic，不计正式完成数，不使用最终eval质量调参。测量/代码正确性达到本阶段目标即冻结，不追加平台建设。
- 本轮实施授权包括有限诊断、必要代码调整和一次独立检查；不包括自动启动正式480配置。下一步先公布实际吞吐、初始化/验证/保存/评估成本、首批与全矩阵预算及外推范围，再由用户确认正式批次。
