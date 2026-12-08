# LLaMA3/GQA 稀疏性结论

## 背景与来源

本文迁自 [AGENTS.md](<../AGENTS.md>) 中的阶段性结论；原记录未注明实验日期及具体结果文件，以下数值按原文保留，尚未重新核验原始产物。运行方法见 [oracle 实验说明](<../experiments/contextual_sparsity/README.md#llama3-8b-gqa-kv-group-run>)。

模型路径：`/home/yang/models/Meta-Llama-3-8B`。该模型为GQA结构：32个query heads、8个KV heads，每个KV group对应4个query heads。

Attention稀疏支持两种粒度：
- `query_head`：默认粒度，在`o_proj`输入前按32个query heads选择/mask，适合分析细粒度head output稀疏性。
- `kv_group`：GQA实用粒度，在8个共享KV groups上选择/mask，更接近真实KV-cache/decode sparse推理可利用的单位。

## 实验结果

LLaMA3-8B oracle attention结果显示，`query_head`和`kv_group`在`keep=0.75`均基本可用；`kv_group`粒度更粗、更实用，但比query-head更敏感。wikitext validation、`seq_len=256`、`num_sequences=64`下：
- Query-head PPL ratio：`keep=0.25`约`2.529`，`keep=0.50`约`1.303`，`keep=0.75`约`1.061`。
- KV-group PPL ratio：`keep=0.25`约`6.218`，`keep=0.50`约`1.402`，`keep=0.75`约`1.073`。

Query-head和KV-group drop分布高度相关。`keep=0.75`时两者都drop 25%的query heads，drop overlap约`65.66%`，随机基线为`25%`；drop Jaccard约`0.492`，随机基线约`0.143`；mask agreement约`82.83%`；KV group drop与组内query-head drop相关系数约`0.737`。因此query-head适合作为细粒度分析参考，但真实GQA稀疏推理应优先评估KV-group。

## 适用边界与待办

这些结论限于上述 oracle 配置，不能直接推导 predictor 质量、KV-cache 搬运收益或端到端加速。后续引用或扩展实验时，应补充原始结果路径和完整参数，分别验证 decode 质量与系统收益。
