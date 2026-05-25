# AGENTS项目说明文档
这是Deja Vu轻量复现项目的工作说明，后续根据实验推进继续更新。

## 项目目的
探索Deja Vu实验，并且轻量化复现。

当前第一阶段目标：验证Deja Vu论文中的上下文稀疏性是否在本地OPT小模型中存在，优先做oracle验证，暂不训练sparsity predictor。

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
- experiments/contextual_sparsity/：上下文稀疏性oracle验证实验代码
  - run_oracle_sparsity.py：主实验CLI
  - data.py：使用datasets读取本地wikitext/c4并构造token blocks
  - hooks.py：通过forward hooks记录dense oracle mask并应用sparse mask
  - metrics.py：聚合loss/ppl/KL/logit MSE/top-1 agreement/layer coverage等指标
  - README.md：实验说明和运行命令

## 项目数据
### 数据集
准备了两个数据集，分别是wikitext和c4
-  ~/datasets/wikitext
-  ~/datasets/c4

默认实验优先使用wikitext validation；c4可作为复核数据集。

### 模型权重
使用opt模型，准备了opt-125m opt-350m opt-1.3b opt-6.7b的权重
-  ~/models/opt-125m
-  ~/models/opt-350m
-  ~/models/opt-1.3b
-  ~/models/opt-6.7b

默认优先跑opt-125m和opt-350m；opt-1.3b和opt-6.7b通过同一实验脚本支持，但需要注意GPU显存。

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
- 不要直接修改`models/opt/modeling_opt.py`来实现当前oracle实验；优先通过实验目录中的hooks注入行为。
- `outputs/`为实验产物目录，不应纳入版本控制。
- 后续若进入predictor训练阶段，应基于oracle实验中确认的MLP/attention稀疏指标设计数据收集和训练脚本。
