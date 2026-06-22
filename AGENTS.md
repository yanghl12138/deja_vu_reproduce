# AGENTS项目说明文档
这是Deja Vu轻量复现项目的工作说明，后续根据实验推进继续更新。

## 项目目的
探索Deja Vu实验，并且轻量化复现。

当前第一阶段目标：验证Deja Vu论文中的稀疏性现象是否在本地OPT小模型中存在。推荐顺序是先测dense模型中组件重要性是否集中，再做oracle contextual sparsity验证，最后训练sparsity predictor。

## 项目依赖
使用uv管理python项目。

当前已使用的主要依赖：
- torch
- transformers
- numpy
- datasets
- pyarrow

可自主添加合适的依赖完成项目，但应优先保持实验脚本轻量、可复现。

## 项目结构
- models/： 是从transformers库提取的模型结构代码
- reference/： Deja Vu的论文和实验代码
- experiments/common/：多模型实验公共适配层，集中管理模型加载、decoder layer探测、MLP/Attention target语义、hook handle生命周期；Attention target支持`query_head`和GQA `kv_group`两种粒度，后续新增模型应优先扩展这里
- experiments/component_sparsity/：MLP neurons和Attention heads原生重要性集中度测量，当前支持OPT/ReLU FFN和LLaMA/SwiGLU
  - analyze_components.py：主实验CLI，只运行dense forward并记录组件importance统计
  - metrics.py：coverage/top1_share/entropy/effective_count/gini/zero_ratio等指标
  - README.md：实验说明、指标解释和运行命令
- experiments/contextual_sparsity/：上下文稀疏性oracle验证实验代码
  - run_oracle_sparsity.py：主实验CLI
  - data.py：使用datasets读取本地wikitext/c4并构造token blocks
  - hooks.py：通过forward hooks记录dense oracle mask并应用sparse mask
  - metrics.py：聚合loss/ppl/KL/logit MSE/top-1 agreement/layer coverage等指标
  - README.md：实验说明和运行命令
- experiments/predictor/：DejaVu predictor训练和验证实验代码
  - collect_data.py：收集每层MLP/Attention predictor训练数据
  - train_predictor.py：训练单层MLP或Attention predictor
  - eval_predictor.py：评估predictor mask的分类指标和端到端loss
  - models.py：DejaVu低秩线性predictor结构
  - hooks.py：predictor数据收集、mask记录和mask应用hooks
  - report/analysis.md：opt-125m/350m/1.3b/6.7b predictor闭环实验结论
- experiments/decode_sparsity/：KV cache teacher-forced decode阶段稀疏性验证
  - run_decode_sparsity.py：主实验CLI，先验证decode oracle sparse loss，再验证已有predictor在decode hidden state上的有效性
  - README.md：实验口径、指标解释和运行命令

## 项目数据
### 数据集
准备了两个数据集，分别是wikitext和c4
-  ~/datasets/wikitext
-  ~/datasets/c4

默认实验优先使用wikitext validation；c4可作为复核数据集。
predictor训练数据应优先从wikitext train或C4 train shard收集，端到端评估再使用wikitext validation，避免训练和评估使用同一批token。

### 模型权重
主要使用OPT模型，另有LLaMA2-7B和LLaMA3-8B用于扩展验证；本地已准备以下权重：
-  ~/models/opt-125m
-  ~/models/opt-350m
-  ~/models/opt-1.3b
-  ~/models/opt-6.7b
-  /home/yang/models/Llama-2-7b-chat-hf
-  /home/yang/models/Meta-Llama-3-8B

默认优先跑opt-125m和opt-350m；opt-1.3b和opt-6.7b通过同一实验脚本支持，但需要注意GPU显存。

## 前置实验：组件原生稀疏性测量
实验目录：`experiments/component_sparsity/`

核心思路：
1. 只运行dense forward，不应用sparse mask。
2. MLP importance使用输出投影前的intermediate activation：OPT为`activation(fc1_output).abs()`，LLaMA/SwiGLU为`abs(silu(gate_proj(x)) * up_proj(x))`。
3. Attention importance使用输出投影前head output的L2 norm：OPT为`out_proj`前，LLaMA为`o_proj`前；默认粒度为`query_head`，GQA模型可显式使用`--attn-granularity kv_group`按共享KV head分组统计。
4. 输出每层coverage、top1_share、normalized_entropy、effective_fraction、gini；MLP额外输出zero_ratio和near_zero_ratio。

默认运行命令：
```bash
uv run python experiments/component_sparsity/analyze_components.py \
  --models opt-125m opt-350m \
  --dataset wikitext \
  --split validation \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --output-dir outputs/component_sparsity
```

实验输出：
- summary.json：参数和全局聚合结果
- results.csv：按模型、组件和keep_frac聚合的结果
- layer_stats.jsonl：每层、每种keep_frac的统计

## 当前实验：上下文稀疏性oracle验证
实验目录：`experiments/contextual_sparsity/`

核心思路：
1. 对每个batch先运行dense forward。
2. 在dense forward中记录每层MLP activation和attention head output norm，并生成oracle top-k mask。
   - OPT保持原有实验口径：MLP记录`activation(fc1_output)`并在`fc1`输出处mask；Attention记录`out_proj`前head output norm。
   - LLaMA/SwiGLU使用独立口径：MLP记录并mask `down_proj`输入，即`silu(gate_proj(x)) * up_proj(x)`；Attention记录并mask `o_proj`前head output norm，默认`query_head`粒度，GQA模型可用`kv_group`粒度验证共享KV group稀疏性。
3. 再运行sparse forward，应用同一组oracle mask。
4. 比较dense/sparse的loss、ppl、KL、logit MSE、top-1 agreement，并输出每层coverage。

默认正式运行命令：
```bash
uv run python experiments/contextual_sparsity/run_oracle_sparsity.py \
  --models opt-125m opt-350m \
  --dataset wikitext \
  --split validation \
  --seq-len 256 \
  --num-sequences 64 \
  --batch-size 1 \
  --device cuda \
  --dtype float16 \
  --output-dir outputs/contextual_sparsity
```

快速smoke test：
```bash
uv run python experiments/contextual_sparsity/run_oracle_sparsity.py \
  --models opt-125m \
  --dataset wikitext \
  --seq-len 64 \
  --num-sequences 2 \
  --batch-size 1 \
  --device cpu \
  --dtype float32 \
  --mlp-keep-fracs 1.0 \
  --attn-keep-fracs 1.0 \
  --output-dir outputs/contextual_sparsity_smoke
```

正确性基线：`mlp_keep_frac=1.0` 且 `attn_keep_frac=1.0` 时，sparse输出应与dense输出对齐，`loss_delta=0.0`、`logit_mse=0.0`、`top1_agreement=1.0`。

实验输出：
- summary.json：参数和聚合结果
- results.csv：每个模型和稀疏配置的结果行
- layer_stats.jsonl：每层retained fraction和coverage

## LLaMA3/GQA 稀疏性结论
模型路径：`/home/yang/models/Meta-Llama-3-8B`。该模型为GQA结构：32个query heads、8个KV heads，每个KV group对应4个query heads。

Attention稀疏支持两种粒度：
- `query_head`：默认粒度，在`o_proj`输入前按32个query heads选择/mask，适合分析细粒度head output稀疏性。
- `kv_group`：GQA实用粒度，在8个共享KV groups上选择/mask，更接近真实KV-cache/decode sparse推理可利用的单位。

LLaMA3-8B oracle attention结果显示，`query_head`和`kv_group`在`keep=0.75`均基本可用；`kv_group`粒度更粗、更实用，但比query-head更敏感。wikitext validation、`seq_len=256`、`num_sequences=64`下：
- Query-head PPL ratio：`keep=0.25`约`2.529`，`keep=0.50`约`1.303`，`keep=0.75`约`1.061`。
- KV-group PPL ratio：`keep=0.25`约`6.218`，`keep=0.50`约`1.402`，`keep=0.75`约`1.073`。

Query-head和KV-group drop分布高度相关。`keep=0.75`时两者都drop 25%的query heads，drop overlap约`65.66%`，随机基线为`25%`；drop Jaccard约`0.492`，随机基线约`0.143`；mask agreement约`82.83%`；KV group drop与组内query-head drop相关系数约`0.737`。因此query-head适合作为细粒度分析参考，但真实GQA稀疏推理应优先评估KV-group。

## 工作约定
- 实验推进顺序：component sparsity -> oracle contextual sparsity -> predictor。
- 不要直接修改`models/opt/modeling_opt.py`来实现当前稀疏性实验；优先通过实验目录中的hooks注入或记录行为。
- `outputs/`为实验产物目录，不应纳入版本控制。
- predictor训练阶段位于`experiments/predictor/`；当前已完成opt-125m、opt-350m、opt-1.3b、opt-6.7b闭环。
- DejaVu predictor结构按低秩线性复现：`Linear(hidden, rank, bias=False) -> Linear(rank, target, bias=False)`，默认rank=1000。
- predictor当前兼容OPT和LLaMA2；OPT保持`fc1`输出importance和`out_proj`前head output口径，LLaMA2/SwiGLU的MLP target为`down_proj`输入，即`abs(silu(gate_proj(x)) * up_proj(x))`，attention target为`o_proj`输入的head norm。
- LLaMA2 MLP predictor应同时保留`importance > 0`原始DejaVu标签baseline和top-k标签baseline；SwiGLU几乎没有严格零激活，原始nonzero标签可能接近全正例。
- 当前predictor实验结论：Attention predictor可复现一定有效性；MLP predictor在`importance > 0`训练标签和top-k推理设置下端到端失效，combined结果主要被MLP predictor拖垮。
- decode阶段验证位于`experiments/decode_sparsity/`；推荐顺序是先跑oracle decode sparsity，确认KV cache decode下oracle mask有效，再加载已有prefill predictor做zero-shot decode predictor评估。
