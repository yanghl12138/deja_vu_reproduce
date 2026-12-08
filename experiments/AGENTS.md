# 实验目录工作约定

本文件仅约束实验实现；项目环境、资源位置和文档分工见 [项目说明](<../AGENTS.md>)。

- 安排实验时必须给出依赖/并行边界、快速资源估算来源、初始派发依据与运行期调整方式；预算内主动并行，不默认串行或 GPU 独占。估算优先复用历史记录与元数据，不以 profiling 或并发试探作为启动门槛；未知项在正式执行中修正。执行细则与轻量队列见 [资源调度说明](<common/RESOURCE_SCHEDULING.md>)。
- 优先通过 hooks 注入或记录稀疏行为，不直接修改模型实现来做实验。
- 多模型适配优先复用和扩展 `common/`，统一管理模型加载、decoder layer 探测、target 语义及 hook 生命周期。
- 不混用 OPT/ReLU 与 LLaMA/SwiGLU 的 MLP target；attention 明确区分 `query_head` 与 GQA `kv_group`。具体口径见 [组件测量](<component_sparsity/README.md#测量口径>)、[oracle 实验](<contextual_sparsity/README.md#llama2-7b-run>) 和 [predictor 实验](<predictor/README.md>)。
- Oracle 全保留正确性基线和检查命令见 [oracle smoke test](<contextual_sparsity/README.md#quick-smoke-test>)；decode 的 KV-cache 对齐检查使用 [decode 实验说明](<decode_sparsity/README.md#smoke-test>)，不混用两者口径。
- 权重缓存对象、在线信息边界及模拟结果的解释限制见 [decode 缓存说明](<decode_sparsity/README.md#system-goal-predictor-driven-prefetch-and-hotcold-weight-caching>) 与 [时间局部性口径](<decode_sparsity/README.md#temporal-locality>)。
