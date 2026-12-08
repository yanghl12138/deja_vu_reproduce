# DejaVu 轻量复现项目

## 项目目标
探索并轻量复现 DejaVu，先验证本地小模型中的组件重要性集中与上下文稀疏性，再训练 predictor，并扩展到 decode、时间局部性与权重缓存研究。

实验顺序：component sparsity → oracle contextual sparsity → predictor；decode 先验证 oracle，再评估 prefill predictor 的 zero-shot 有效性。

## 环境与依赖
- 使用 `uv` 管理 Python 项目：`uv sync` 安装依赖，`uv run python <script>` 运行实验。
- 主要依赖：torch、transformers、numpy、datasets、pyarrow。
- 可按需添加依赖，但优先保持脚本轻量、可复现。

## 目录与文档
- `models/`：从 Transformers 提取的模型代码。
- `reference/`：DejaVu 论文与参考实现。
- `experiments/common/`：多模型公共适配层；实验开发规则见 [实验目录约定](<experiments/AGENTS.md>)。
- [组件稀疏性实验](<experiments/component_sparsity/README.md>)：dense forward 重要性集中度测量。
- [上下文稀疏性实验](<experiments/contextual_sparsity/README.md>)：oracle mask 与 dense/sparse 质量对比。
- [Predictor 实验](<experiments/predictor/README.md>)：训练数据收集、低秩 predictor 训练和评估。
- [Decode 实验](<experiments/decode_sparsity/README.md>)：KV-cache decode、时间局部性和权重驻留模拟。
- [讨论与实验总结](<discussion/README.md>)：用户讨论、研究设计、实验结论与来源索引。
- `outputs/`：原始实验产物，不纳入版本控制。

## 数据与模型
- 数据集：`~/datasets/wikitext`、`~/datasets/c4`。
- 默认评估使用 wikitext validation，C4 用于复核；predictor 训练优先使用 wikitext train 或 C4 train shard，避免训练与评估使用同一批 token。
- OPT 权重：`~/models/opt-125m`、`~/models/opt-350m`、`~/models/opt-1.3b`、`~/models/opt-6.7b`。
- 扩展权重：`/home/yang/models/Llama-2-7b-chat-hf`、`/home/yang/models/Meta-Llama-3-8B`。
- 默认先跑 opt-125m / opt-350m；较大模型注意 GPU 显存。各实验支持的架构、参数和命令见对应 README。

## 项目管理约定
- 根级项目说明只维护项目目标、环境依赖、资源位置、目录导航和通用管理规则，不承载具体实验细节。
- 开发约束按目录维护；实验相关规则见 [实验目录约定](<experiments/AGENTS.md>)，各实验的方法、参数、验证基线及实现限制由对应 README 维护。
- 用户讨论、阶段结论和数据总结写入 `discussion/` 并更新索引；其他文档通过链接引用，避免重复维护正文。
- 调整目录或迁移文档时同步更新导航与引用，保留必要的历史入口；原始实验产物与总结文档分开管理。
