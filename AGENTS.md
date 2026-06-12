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
- experiments/component_sparsity/：MLP neurons和Attention heads原生重要性集中度测量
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

## 项目数据
### 数据集
准备了两个数据集，分别是wikitext和c4
-  ~/datasets/wikitext
-  ~/datasets/c4

默认实验优先使用wikitext validation；c4可作为复核数据集。
predictor训练数据应优先从wikitext train或C4 train shard收集，端到端评估再使用wikitext validation，避免训练和评估使用同一批token。

### 模型权重
使用opt模型，准备了opt-125m opt-350m opt-1.3b opt-6.7b的权重
-  ~/models/opt-125m
-  ~/models/opt-350m
-  ~/models/opt-1.3b
-  ~/models/opt-6.7b

默认优先跑opt-125m和opt-350m；opt-1.3b和opt-6.7b通过同一实验脚本支持，但需要注意GPU显存。

## 前置实验：组件原生稀疏性测量
实验目录：`experiments/component_sparsity/`

核心思路：
1. 只运行dense forward，不应用sparse mask。
2. MLP importance使用`activation(fc1_output).abs()`。
3. Attention importance使用`out_proj`前每个head output的L2 norm。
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

## 工作约定
- 实验推进顺序：component sparsity -> oracle contextual sparsity -> predictor。
- 不要直接修改`models/opt/modeling_opt.py`来实现当前稀疏性实验；优先通过实验目录中的hooks注入或记录行为。
- `outputs/`为实验产物目录，不应纳入版本控制。
- predictor训练阶段位于`experiments/predictor/`；当前已完成opt-125m、opt-350m、opt-1.3b、opt-6.7b闭环。
- DejaVu predictor结构按低秩线性复现：`Linear(hidden, rank, bias=False) -> Linear(rank, target, bias=False)`，默认rank=1000。
- 当前predictor实验结论：Attention predictor可复现一定有效性；MLP predictor在`importance > 0`训练标签和top-k推理设置下端到端失效，combined结果主要被MLP predictor拖垮。
