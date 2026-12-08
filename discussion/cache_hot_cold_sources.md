# DejaVu 权重冷热缓存调研：来源索引与核验记录

检索日期：2026-11-02（Asia/Shanghai）。研究问题：利用激活需求的时间局部性，协同设计 DejaVu 预取器与权重冷热缓存。

## 1. 阅读与证据说明

- 本次为面向设计的定向综述，不是穷尽性系统综述；纳入 15 项核心论文，SLRU/LRU/LFU 作为机制基线另列，不虚构其首创文献。
- **T**：读取论文正文中与缓存/预取有关的章节；不代表逐字审阅整篇。**M**：核对一手元数据或摘要。**C**：读取所列源代码；不代表完整代码审计或运行验证。**D**：官方项目文档。
- arXiv HTML/论文页出现 PDF 链接，只证明开放入口存在；除 DynamicInfer 外，本次没有下载并验证 PDF 字节。HTML 阅读不等于 PDF 验证。
- 引用数不是筛选和推荐依据。除下表两项外均记为“未获取：本次未查询引用统计”，不把缺失当作 0。项目 star 数、搜索引擎的相对发表时间也未作为质量依据。
- 论文结果均为作者报告，本项目没有复现实测；“我们的建议”均是迁移推导，不是论文对本项目有效性的保证。

## 2. 核心论文元数据

| ID | 标题与作者 | 年份／渠道／标识 | 正文、PDF与代码状态 | 引用数 |
|---|---|---|---|---|
| P01 | **Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time**；Zichang Liu, Jue Wang, Tri Dao, Tianyi Zhou, Binhang Yuan, Zhao Song, Anshumali Shrivastava, Ce Zhang, Yuandong Tian, Christopher Ré, Beidi Chen | ICML 2023，PMLR 202:22137–22176；arXiv:2310.17157v1 | T：[正文](https://arxiv.org/html/2310.17157v1)，M：[正式页](https://proceedings.mlr.press/v202/liu23am.html)；[PDF入口](https://proceedings.mlr.press/v202/liu23am/liu23am.pdf)，工具不支持解析该响应；[作者代码](https://github.com/FMInference/DejaVu) | 未获取 |
| P02 | **PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU**；Yixin Song, Zeyu Mi, Haotong Xie, Haibo Chen | 2023首版，SOSP 2024；arXiv:2312.12456v2；DOI:10.1145/3694715.3695964 | T：[正文](https://arxiv.org/html/2312.12456v2)；[PDF入口](https://arxiv.org/pdf/2312.12456v2)，未验证字节；[代码](https://github.com/Tiiny-AI/PowerInfer)（旧 SJTU-IPADS 地址本次重定向至此） | 未获取 |
| P03 | **LLM in a flash: Efficient Large Language Model Inference with Limited Memory**；Keivan Alizadeh, Iman Mirzadeh, Dmitry Belenko, S. Karen Khatamifard, Minsik Cho, Carlo C Del Mundo, Mohammad Rastegari, Mehrdad Farajtabar | 2023首版，ACL 2024；arXiv:2312.11514v3；ACL ID:2024.acl-long.678 | T：[正文](https://arxiv.org/html/2312.11514v3)，M：[Apple官方页](https://machinelearning.apple.com/research/efficient-large-language)；[PDF入口](https://arxiv.org/pdf/2312.11514v3)，未验证字节；本次未核验官方代码发布 | 未获取 |
| P04 | **PowerInfer-2: Fast Large Language Model Inference on a Smartphone**；Zhenliang Xue, Yixin Song, Zeyu Mi, Xinrui Zheng, Yubin Xia, Haibo Chen | 2024；arXiv:2406.06282v3；本次所查 arXiv 页未标正式会场，不补填 | T：[正文](https://arxiv.org/html/2406.06282v3)，M：[记录](https://arxiv.org/abs/2406.06282)，D：[项目页](https://powerinfer.ai/v2/)；[PDF入口](https://arxiv.org/pdf/2406.06282v3)，未验证字节；未单独核验完整手机实现发布 | 未获取 |
| P05 | **DynamicInfer: Runtime-Aware Sparse Offloading for LLMs Inference on a Consumer-Grade GPU**；Zhui Zhu, Weichen Zhang, Zhenghan Zhou, Yunhao Liu, Fan Dang | ICLR 2026；会议记录 hash:0b9762d1f15c68057275fa18d384c1a8；DOI/arXiv ID本次未核验 | M：[正式页](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0b9762d1f15c68057275fa18d384c1a8-Abstract-Conference.html)；T：[正式PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/0b9762d1f15c68057275fa18d384c1a8-Paper-Conference.pdf)，HTTP 200、882851字节、`%PDF-`签名及pdftotext解析成功，首页标题作者相符；本次未定位核验官方代码 | 未获取 |
| P06 | **NeuroPrefetcher: Storage-Aware Sparse LLM Inference via Delta Prefetching**；Nobel Dhar, Md Romyull Islam, Xuechen Zhang, Gongjin Sun, Sahidul Islam, Bobin Deng, Kun Suo | ICPP 2026；arXiv:2608.22643v1（2026-08-23）；DOI:10.1145/3832810.3832862 | T：[正文](https://arxiv.org/html/2608.22643v1)，C/D：[代码](https://github.com/nobeldhar/NeuroPrefetcher)；[PDF入口](https://arxiv.org/pdf/2608.22643v1)，未验证字节；README仍写To appear，正文列会议日期2026-09-28至10-01，保留版本差异 | 未获取 |
| P07 | **MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache**；Leyang Xue, Yao Fu, Zhan Lu, Chuanhao Sun, Luo Mai, Mahesh Marina（按正文及仓库引用） | 2024首版／2025-03-12 v3；arXiv:2401.14361v3；正式会场未独立核验 | T：[正文](https://arxiv.org/html/2401.14361v3)，M：[记录](https://arxiv.org/abs/2401.14361)，D：[代码](https://github.com/EfficientMoE/MoE-Infinity)；[PDF入口](https://arxiv.org/pdf/2401.14361v3)，未验证字节；abs作者字段与HTML有冲突，见第6节 | 未获取 |
| P08 | **ProMoE: Fast MoE-based LLM Serving using Proactive Caching**；Xiaoniu Song, Zihang Zhong, Rong Chen, Haibo Chen | 2024首版／2025-09-01 v3；arXiv:2410.22134v3；本次未独立核验正式会场 | T：[正文](https://arxiv.org/html/2410.22134v3)，C：[代码](https://github.com/promoe-opensource/promoe)；[PDF入口](https://arxiv.org/pdf/2410.22134v3)，未验证字节 | 未获取 |
| P09 | **Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models**；Keisuke Kamahori, Tian Tang, Yile Gu, Kan Zhu, Baris Kasikci（v3） | 2024首版／2025-05-01 v3；ICLR 2025；arXiv:2402.07033v3 | T：[正文](https://arxiv.org/html/2402.07033v3)，M：[记录](https://arxiv.org/abs/2402.07033)，C：[代码](https://github.com/efeslab/fiddler)；[PDF入口](https://arxiv.org/pdf/2402.07033v3)，未验证字节；公开原型早于v3 | 未获取 |
| P10 | **HybriMoE: Hybrid CPU-GPU Scheduling and Cache Management for Efficient MoE Inference**；Shuzhang Zhong, Yanfan Sun, Ling Liang, Runsheng Wang, Ru Huang, Meng Li | DAC 2025（arXiv明确Accepted by DAC25）；arXiv:2504.05897v1 | T：[正文](https://arxiv.org/html/2504.05897v1)，M：[记录](https://arxiv.org/abs/2504.05897)，[作者仓库入口](https://github.com/PKU-SEC-Lab/HybriMoE)；[PDF入口](https://arxiv.org/pdf/2504.05897v1)，未验证字节；未完成源码审计 | 未获取 |
| P11 | **Mira: Memory-Efficient MoE Inference Using Adaptive Caching and Predictive Expert Staging**；Sanjali Yadav, Bahar Asgari | 2026-09-29预印本；arXiv:2609.38090v1；未核验正式发表 | T：[正文](https://arxiv.org/html/2609.38090v1)，M：[记录](https://arxiv.org/abs/2609.38090)；[PDF入口](https://arxiv.org/pdf/2609.38090v1)，未验证字节；本次未核验官方代码 | 未获取 |
| P12 | **2Q: A Low Overhead High Performance Buffer Management Replacement Algorithm**；Theodore Johnson, Dennis Shasha | VLDB 1994，439–450；DBLP ID:conf/vldb/JohnsonS94；DOI未核验 | M/C：元数据由检索与后续文献参考表佐证；[原始PDF入口](https://www.vldb.org/conf/1994/P439.PDF)响应工具不支持解析，**未读原文全文**；实现证据见第4节 | 未获取 |
| P13 | **ARC: A Self-Tuning, Low Overhead Replacement Cache**；Nimrod Megiddo, Dharmendra S. Modha | FAST 2003；USENIX记录ID270366；DOI未核验 | M/C：[USENIX一手页](https://www.usenix.org/conference/fast-03/arc-self-tuning-low-overhead-replacement-cache)与实现；该页提供开放PDF，本次未解析PDF全文 | 未获取 |
| P14 | **TinyLFU: A Highly Efficient Cache Admission Policy**；Gil Einziger, Roy Friedman, Ben Manes | 2015预印本／ACM TOS 13(4),2017；arXiv:1512.00727；DOI:10.1145/3149371 | M/C：[arXiv](https://arxiv.org/abs/1512.00727)、[出版商存入Crossref的元数据](https://api.crossref.org/works/10.1145/3149371)；[PDF入口](https://arxiv.org/pdf/1512.00727)，未验证字节；工程机制参见Caffeine | Crossref `is-referenced-by-count`=147，访问2026-11-02；不是Scholar/S2计数 |
| P15 | **FIFO Queues Are All You Need for Cache Eviction**；Juncheng Yang, Yazhuo Zhang, Ziyue Qiu, Yao Yue, Rashmi Vinayak | SOSP 2023，130–149；DOI:10.1145/3600006.3613147 | M/C：[作者机构页](https://pdl.cmu.edu/PDL-FTP/Storage/FIFOqueues-SOSP23_abs.shtml)、[Crossref](https://api.crossref.org/works/10.1145/3600006.3613147)；[作者PDF入口](https://junchengyang.com/publication/sosp23-s3fifo.pdf)，本次未解析PDF全文；实现证据见第4节 | Crossref `is-referenced-by-count`=72，访问2026-11-02；不同平台不混用 |

## 3. 正文证据定位与适用边界

| ID | 关键章节／已核验事实 | 不能据此断言 |
|---|---|---|
| P01 | §3.3、§4.3：跨层hidden state缓变，异步lookahead；§4.4硬件感知稀疏执行 | 原论文已经完成CPU–GPU权重冷热缓存与PCIe预取系统；跨层缓变等于跨token mask可以复用 |
| P02 | §3.1热度偏斜；§3.2小batch CPU直接计算与搬权重比较；§5.2 neuron table；§6离线profiling+ILP放置 | 主机制是在线LRU替换，或每次冷需求都搬GPU；原生SwiGLU与ReLU具有相同收益 |
| P03 | §3.1 predictor及最近k token预测需求权重并集；§3.2 row-column bundling、共激活配对负结果；§3.3预分配与尾部填洞 | 复用旧激活值；固定窗口自动满足任何硬字节预算；少搬字节一定更快 |
| P04 | §4.2 fixed/hot/cold三区，hot cluster-LRU与cold neuron-LRU，batch变化调分区；§4.3流水线；§4.4不同权重I/O粒度 | hot区永不淘汰；温度就是一个全局LFU计数；手机UFS最优块大小可直接迁到PCIe |
| P05 | §4.2异步跨层预测/搬运；§4.3 macro历史热度+micro当前预测；附录E.3 `v=a+λf`、容量与通信约束、热项驻留、逐层贪心；附录E.4负载感知阈值 | 这是纯缓存算法独立收益；预测分类误差约束自动保证本项目PPL；所有层预算在线全局最优 |
| P06 | §3.1 dense prefix+sparse suffix；§3.4 incoming/outgoing差集与slot map；§3.5 neuron-major布局、staging/scatter；§4.5作者测得82–85%复用 | 该数值对OPT top-k必然成立；其单步active-set缓存等于LFU；文中对DejaVu“到层才预测”的概括完全准确（与P01 lookahead设计不符） |
| P07 | §4.3–4.7 request级EAM、prefill/decode分开、历史请求余弦匹配、使用/复用概率与层距离优先级、下一层预取 | 简单全局LFU/LRU；当前开源版等于论文高性能版本 |
| P08 | §4 GoodPred=Accuracy×FetchRate；§5 precise优先、chunk边界切换、router后提前报需求、先算ready专家；§6.1 per-layer LRU且预取也touch | 采用误预取隔离的独立热区准入；已提交传输就是ready命中 |
| P09 | §3.3–3.4 离线热门专家GPU放置；以CPU计算成本与搬权重GPU计算成本比较决定路径 | 每个miss一定搬权重；存在与本项目相同的在线冷热晋升/淘汰算法 |
| P10 | §IV-B基于负载的CPU/GPU/PCIe调度；§IV-C后三层预测和收益排序；§IV-D MRS：`S=α TopP(s)+(1−α)S` | router分数能直接替代本项目activation importance；稀疏MLP天然具有可见router真需求 |
| P11 | §IV-C HOT+STAGE；§IV-D窗口路由量和服务来源反馈、周期且有限次交换；§IV-E i→i+2 staging、去重与过期 | CPU-served指CPU算专家（实际是CPU内存取权重）；缓存单独造成其全部加速；仅据文字即可无歧义复现完整打分器 |

## 4. 社区项目：可定位实现与版本

固定commit只表示本次读到的快照，不等于经过复现或安全/正确性审计。可变分支与固定快照的版本关系未验证处均不作等价保证。

### 4.1 稀疏执行与专家系统

1. **DejaVu**：[官方仓库](https://github.com/FMInference/DejaVu)，原论文直接给出此链接。本次主要核验P01正文及本地实验适配，不把本地复现当作官方系统性能证据。
2. **PowerInfer**：[仓库](https://github.com/Tiiny-AI/PowerInfer)，[commit API](https://api.github.com/repos/Tiiny-AI/PowerInfer/commits?per_page=1)返回 `8bd56d69906c9d2dba4d3bf6899763401e01a9a4`（2026-05-11）。D：读取[README](https://github.com/Tiiny-AI/PowerInfer/blob/8bd56d69906c9d2dba4d3bf6899763401e01a9a4/README.md)，说明profile activation、GPU索引与VRAM budget；TODO仍列OPT代码发布未完成，因此不能据论文OPT实验推定当前开源OPT路径可直接用。本次未核验该仓库缓存核心源码。
3. **NeuroPrefetcher**：[commit API](https://api.github.com/repos/nobeldhar/NeuroPrefetcher/commits?per_page=1)返回 `4c47f08b37e5b498ac0056c874b7aea45fc616fa`（2026-08-25）。C：
   - [SparseIO](https://github.com/nobeldhar/NeuroPrefetcher/blob/4c47f08b37e5b498ac0056c874b7aea45fc616fa/engine/sparse_io.py)：`load_and_update`用`np.setdiff1d`算incoming/outgoing，`find_runs_gap1`合并连续行，`_first_token_load`初始化，`_scatter_interleaved`搬入缓冲。
   - [DecodeEngine](https://github.com/nobeldhar/NeuroPrefetcher/blob/4c47f08b37e5b498ac0056c874b7aea45fc616fa/engine/decode_engine.py)：`_forward_v1`在dense prefix计算时开I/O线程，进入sparse suffix前`join`；`_forward_v2`有pool/overflow路径，不能把v1异步行为泛化到所有降级路径。
   - [WeightCacheV2](https://github.com/nobeldhar/NeuroPrefetcher/blob/4c47f08b37e5b498ac0056c874b7aea45fc616fa/engine/weight_cache_v2.py)：`allocate_mlp_buffers`含runtime reserve、NvMap handle限制和mmap/scratch回退（此文件读取的是main；提交API提供上述快照，迁移前仍应复核固定版本）。
   - 迁移前特别测试可变active count、slot map与计算使用的buffer索引一致性；静态阅读不能证明所有空洞/收缩路径正确。源码计算每neuron `3*4096*2=24576` bytes，即24 KiB；正文写24.5 KiB存在单位/表述差异，字节核算以实际格式为准。
4. **MoE-Infinity**：[官方README](https://raw.githubusercontent.com/EfficientMoE/MoE-Infinity/main/README.md)明确说HF-friendly开源版本与论文版不同。本次C级源码深读未完成；论文机制来自P07而非README功能清单。版本未固定，不据此给出当前代码全部策略细节。
5. **ProMoE**：[commit API](https://api.github.com/repos/promoe-opensource/promoe/commits?per_page=1)返回 `022f8b22dc11c5fdfbbcee831f6628c14bccf6dd`（2024-10-30）。C：
   - [cache.hpp](https://github.com/promoe-opensource/promoe/blob/022f8b22dc11c5fdfbbcee831f6628c14bccf6dd/src/cpp_worker/cache.hpp)：`CachePolicyLRU::select_for_evict`、`SlotMapperPerLayer::to_slot_idx`；`CacheMngr::prefetched_experts`包括ongoing job，`is_in_cache`不能当ready。
   - [prefetcher.hpp](https://github.com/promoe-opensource/promoe/blob/022f8b22dc11c5fdfbbcee831f6628c14bccf6dd/src/cpp_worker/prefetcher.hpp)：`FetchScheduleWorker::precise_job_queue`、`per_layer_job_queues`、`current_task`；`PrefetchMngr::wait_expert/mark_expert_using`。只核验头文件符号，不声称审计全部调度实现；该快照早于2025 v3论文。
6. **Fiddler**：[commit API](https://api.github.com/repos/efeslab/fiddler/commits?per_page=1)返回 `227715bfd6e8c731b29548eab01d9919c4fe9564`（2024-04-28）。C：[mixtral实现](https://github.com/efeslab/fiddler/blob/227715bfd6e8c731b29548eab01d9919c4fe9564/src/fiddler/mixtral.py)的`FiddlerMixtral.set_expert_loc`、`run_expert_at_cpu`、`mixtral_forward`、`cost_per_expert`。有硬编码popular排序、latency常数及TODO；代价选择原型实际计算sum_cost，不把注释当作严格makespan优化证明。只支持特定16-bit Mixtral/CPU环境的公开原型，不当作2025版本全部实现。

### 4.2 通用缓存工程

7. **Caffeine**：[仓库](https://github.com/ben-manes/caffeine)，[commit API](https://api.github.com/repos/ben-manes/caffeine/commits/master)返回 `10646b00c14a7837fe16a16a2a7b1f82e5fa3155`（2026-10-25）。C/D：
   - [FrequencySketch](https://github.com/ben-manes/caffeine/blob/10646b00c14a7837fe16a16a2a7b1f82e5fa3155/caffeine/src/main/java/com/github/benmanes/caffeine/cache/FrequencySketch.java)：`ensureCapacity/frequency/increment/reset`；4-bit计数、4个probe、最大15、reset减半。
   - 在常规容量范围、初始化/增长分配时，此快照sketch的long数组有效载荷为`8*nextPow2(max(256,C))`字节（C为传入的容量尺度；极大C受内部上界截断，已有表不会随容量缩小而自动缩表），另外还有数组头、hash索引、队列等；不能称整个缓存只需8 bytes/object。
   - sampleSize约`10*max(C,256)`并有上界，饱和无增量时不推进size，故不是严格每10C次需求重置。
   - [作者设计文档](https://raw.githubusercontent.com/wiki/ben-manes/caffeine/Design.md)：window/main比例hill-climbing、缓冲批处理；read buffer允许丢事件。它是工程参考，不是GPU运行时依赖，也不保证与精确顺序回放完全一致。
8. **libCacheSim**：[仓库](https://github.com/1a1a11a/libCacheSim)，[所查master API](https://api.github.com/repos/1a1a11a/libCacheSim/commits/master)返回 `f7c85f8a538e62129e55e90c0ce4c0f605bd78ba`（2024-08-16）。该日期仅是所查分支快照，**不称整个项目最新版本**。
   - [TwoQ.c](https://github.com/1a1a11a/libCacheSim/blob/f7c85f8a538e62129e55e90c0ce4c0f605bd78ba/libCacheSim/cache/eviction/TwoQ.c)：`TwoQ_find/insert/evict`；Ain resident hit不直接晋升，Aout ghost再次请求才入Am；默认Ain=.25、Aout=.5。
   - [SLRU.c](https://github.com/1a1a11a/libCacheSim/blob/f7c85f8a538e62129e55e90c0ce4c0f605bd78ba/libCacheSim/cache/eviction/SLRU.c)：`SLRU_promote_to_next_seg/SLRU_cool/SLRU_can_insert`；所读master默认4段，非普通双段；插入选择最低可容纳段。后续复现需显式记录变体参数。
   - [ARC.c](https://github.com/1a1a11a/libCacheSim/blob/f7c85f8a538e62129e55e90c0ce4c0f605bd78ba/libCacheSim/cache/eviction/ARC.c)：`ARC_find/_ARC_replace`及`p`，含byte-size扩展；不当作原论文uniform-size算法完全等价。
   - [S3FIFO.c](https://github.com/1a1a11a/libCacheSim/blob/f7c85f8a538e62129e55e90c0ce4c0f605bd78ba/libCacheSim/cache/eviction/S3FIFO.c)：`S3FIFO_find/insert/evict_fifo/evict_main/can_insert`；S=.10、G=.90、move-to-main-threshold=2、insert freq=0；命中加频率，M重插用`MIN(freq,3)-1`。不是“任意第二次访问必升主区”。
   - SLRU/ARC/S3FIFO本轮实际读取master URL；固定链接按同次分支查询SHA整理，未来重放应再核对快照内容，不把可变分支长期稳定当事实。
   - `obj_md_size=0`不等于没有真实元数据；`40`等模拟计费不等于malloc/RSS。S3FIFO对于恰等于S容量对象的can_insert/insert边界也值得测试，不能把实现直接当正确性oracle。

## 5. 检索日志与筛选

实际使用的互补查询族（搜索由主代理及两项独立只读子调研完成）：

- `LLM sparse weight cache temporal locality PowerInfer llm in a flash ShadowLLM`
- `LLM in a flash windowing row column bundling arxiv`
- `PowerInfer 2 neuron cache segmented LRU arxiv`
- `Deja Vu contextual sparsity 2023 paper prefetch`
- `MoE expert cache prefetch hot cold ProMoE MoE-Infinity`，以及指定系统名+`CPU GPU caching prefetch`、2025/2026后续工作
- `TinyLFU S3-FIFO cache admission eviction paper`，以及`2Q ARC SLRU`与作者/官方实现精确查找
- `2026 2025 activation sparse LLM weight cache prefetch neuron cache temporal locality`
- `2026 May November neuron caching weight offloading sparse LLM`
- `DynamicInfer Zhui Zhu hierarchical neuron cache arxiv github`

纳入原则：直接涉及稀疏组件对应权重的分层放置、驻留/淘汰或预测加载；或可解释的通用冷热缓存机制，并具有一手文献/官方实现可核验。优先本项目OPT/MLP/block语义的迁移价值，而非引用数、榜单或作者加速倍数。

补查最近半年（2026-05至11月）后，将NeuroPrefetcher和Mira纳入核心；DynamicInfer为2026正式会议工作。没有据检索结果声称已覆盖所有2026论文。

检索发现但不纳入核心：ShadowLLM主要贡献是稀疏重要性/预测口径；SPIN、ShadowKV等主要针对KV状态；语义/前缀/检索缓存主要缓存其他对象。Neuralink及2026年weight approximation等作为后续布局/稀疏质量方向线索，本次没有充分核验，不据此提出细节结论。PyTorch 2025-11-13 NimbleEdge[稀疏推理文章](https://pytorch.org/blog/beyond-quantization-bringing-sparse-inference-to-pytorch/)搜索片段提到差分权重缓存；web_fetch正文提取不足，未将其性能数字作为核心证据。

## 6. 限制、失败与未解决事项

1. **版本纠正**：PowerInfer仅存在已查v1/v2；猜测v3的HTML请求404后，已根据abs切换v2。SOSP作者域PDF请求跨域重定向，改用可读arXiv HTML完成相关章节核验。
2. **PDF提取**：web_fetch对P01正式PDF报告unsupported content type，不能算已读PDF。DynamicInfer另以公开会议PDF合法请求、签名检查、pdftotext解析并核对首页；缓存的[解析文本](</home/yang/projects/swap/deja_vu_reproduce/outputs/cache_survey_sources/dynamicinfer.txt>)与[原PDF](</home/yang/projects/swap/deja_vu_reproduce/outputs/cache_survey_sources/dynamicinfer.pdf>)仅为gitignored研究中间件，不是要求用户下载的整批论文。初次平台临时目录不能由read工具访问，随后改用workspace outputs；未修改全局配置或安装软件。
3. **2Q与通用论文证据边界**：2Q原文未读，部分元数据索引遇403/反bot；ARC/TinyLFU/S3-FIFO读取一手页/元数据及代码，不把这些标作原始PDF全文阅读。SLRU首创文献未核验，留空不补造。
4. **MoE-Infinity作者冲突**：abs字段未列Chuanhao Sun，v3 HTML及当前仓库引用列出；本索引按后两者保留六人并显式记录冲突，正式引用前应再核对目标PDF/最终出版版。旧题“Offloading-Efficient MoE Model Serving”与新题属于同一arXiv记录，不作两篇计数。
5. **仓库和论文脱节**：Fiddler/ProMoE所查公开commit早于最新论文；MoE-Infinity主动声明实现差别；NeuroPrefetcher v1/v2调度路径不同。存在仓库不等于论文全部实现、可直接复现或已正确支持本地模型。
6. **来源可达性先验**：读取academic-search的FACTS，host匹配2043-2；没有运行环境探测、改写FACTS或绕过访问控制。搜索取消过一次后在用户continue之后继续。部分HTML返回被工具截断，只对可见章节及后续定向抽取范围下结论。
7. **统计限制**：未作统一引用平台抓取，未按CCF等级排序；无统一硬件/精度/质量/容量下的系统横评，故不能从这些文献生成可信“速度排行榜”。

## 7. 本地实验核验入口

- [目标及实验边界](<decode_weight_caching.md>)；[时间局部性实验口径](<../experiments/decode_sparsity/README.md#temporal-locality>)。
- [BlockLayout与指标](</home/yang/projects/swap/deja_vu_reproduce/experiments/decode_sparsity/run_weight_residency_sim.py#L147-L236>)。
- [observe与冷热/LRU策略](</home/yang/projects/swap/deja_vu_reproduce/experiments/decode_sparsity/run_weight_residency_sim.py#L283-L434>)。
- [top-k到block映射与每batch重置](</home/yang/projects/swap/deja_vu_reproduce/experiments/decode_sparsity/run_weight_residency_sim.py#L491-L552>)。

本次没有运行这些实验或修改其代码；原工作区已存在未提交改动，均予以保留。所有本地行号对应本次读取状态，后续代码变化后可能移动。
