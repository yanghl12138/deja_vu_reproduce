# 时间打乱对照学习资源

## Knowledge

- [Schreiber & Schmitz：Typical vs. constrained realisations（TISEAN 作者原文）](https://www.pks.mpg.de/tisean/TISEAN_2.1/docs/surropaper/node6.html)
  首选阅读，重点看“Consider as a toy example”段：不放回打乱保留相同观测值，只改变时间顺序，用于构造保持约束的替代数据。用于解释本课为什么打乱，以及保留什么。
- [Schreiber & Schmitz：The null hypothesis: model class vs. properties](https://www.pks.mpg.de/tisean/TISEAN_2.1/docs/surropaper/node7.html)
  用于后续理解“只规定被保留的统计性质，不一定能够对应到唯一的生成机制”，防止将打乱差值解释为严格因果贡献。
- [SciPy 官方 permutation_test 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)
  后续学习随机化分布与检验用途。当前实验是20次时间打乱的描述性对照，不是调用此函数得出的正式 p 值检验。
- [本项目统计实现](<experiments/decode_sparsity/temporal_metrics.py>) 与[正式对比结果](<outputs/decode_temporal_relu/opt-1.3b_c4_128_20261105/comparison.csv>)
  核查本项目实际打乱的是序列内集合顺序，以及实际/打乱覆盖率和增量；不是统计学一般结论的外部证据。

## 用户指定补充：Predictor coverage手算

- 首选原始依据：[MaskStats](<experiments/predictor/hooks.py#L249-L282>)。分子是predictor选中单元的重要性之和，分母是全部重要性；不是选中数量或predictor概率。
- [OPT重要性定义](<experiments/common/targets.py#L58-L63>)、[dense recorder与独立rollout](<experiments/predictor/eval_predictor.py#L183-L225>)、[逐层等权汇总](<experiments/predictor/eval_predictor.py#L339-L350>)用于核对实际项目口径。
- [第2课](<lessons/0002-predictor-coverage.html>)和[速查卡](<reference/predictor-coverage-card.html>)服务于本次明确问题，不改写原有时间局部性Mission；尚未获得用户练习答案。

## Wisdom (Communities)

本课聚焦设计目的，暂不引入社区参与任务。

## Gaps

尚未覆盖非平稳性、局部主题变化与交换性；不能据本课或本次差值宣布严格因果效应或正式显著性检验成立。
