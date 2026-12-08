# OPT predictor 2×2 首批正式结果（2026-11-04）

## 完成范围

首批 **4/4个配置完成**：OPT-125M、WikiText训练、256个256-token块、seed=0、k=0.3（K=922），A–D四种方法。完整冻结矩阵为 **4/480完成、476待运行、0失败**，本次没有自动扩大范围。

- 全部12层分别训练：共48个层任务，每层4096次成功更新、effective batch=512、microbatch=128、predictor FP32，teacher/cache FP16，TF32关闭。
- 每层32次完整128-block独立validation；用importance coverage选best。48个best均在第4096步，与对应last权重逐张量完全一致。
- best/last仍分别完成WikiText和C4两个512×256-token冻结eval池的评估，共16项，未因权重相同跳过计算。
- A–D按层配对的初始化、训练子集与最终样本流哈希完全一致；last保留optimizer、sampler与RNG状态。
- 每项评估核验1536条block记录（dense/oracle/predictor各512条）与6144条逐层记录；从原始记录重算的指标与汇总精确一致，检查点及评估产物哈希通过。

科学定义沿用[冻结协议](<opt_predictor_factorial_protocol.md>)；运行管理沿用[用户批准的轻量修订](<opt_predictor_factorial_optimization.md#8-用户批准的-experiment-first-恢复修订2026-11-04>)，未改源码、模型代码或冻结协议。代码身份：`61d49b3fa8464c6dcfb84e04ad747b0aef2c521f8b178616c0fcd1413679c6e6`。

## 主要结果

ΔNLL为predictor sparse NLL减dense NLL，越小越好。PPL比为predictor PPL/dense PPL，越接近1越好。best/last指标完全相同，表中只展示一份，完整16行见[结果表](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/first_batch_results.csv>)。

| 方法 | 标签 | 损失 | WikiText ΔNLL | WikiText PPL比 | C4 ΔNLL | C4 PPL比 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A | nonzero | pos-weighted BCE | **0.016296** | **1.016430** | **0.035850** | **1.036500** |
| B | top-k | pos-weighted BCE | 0.538657 | 1.713703 | 0.881097 | 2.413547 |
| C | nonzero | pos-weighted BCE + importance | 0.018825 | 1.019003 | 0.041210 | 1.042071 |
| D | top-k | pos-weighted BCE + importance | 0.221547 | 1.248006 | 0.457704 | 1.580440 |

| 路径 | WikiText NLL | WikiText PPL | C4 NLL | C4 PPL |
| --- | ---: | ---: | ---: | ---: |
| Dense | 4.020013 | 55.701822 | 3.476048 | 32.331697 |
| Oracle | 4.020051 | 55.703938 | 3.476032 | 32.331171 |
| Predictor A | 4.036309 | 56.617001 | 3.511898 | 33.511807 |
| Predictor B | 4.558669 | 95.456384 | 4.357145 | 78.034068 |
| Predictor C | 4.038838 | 56.760344 | 3.517258 | 33.691927 |
| Predictor D | 4.241560 | 69.516192 | 3.933752 | 51.098320 |

各方法及best/last的dense、oracle聚合指标精确一致。

### 机制指标

下表是按层macro平均的importance coverage recall。它来自**dense teacher-forced特征**，用于机制解释，不等同于稀疏链路中的覆盖率。上表LM质量的predictor mask使用**当前稀疏rollout特征**，不是预录的dense predictor mask。

| 方法 | WikiText coverage recall | C4 coverage recall |
| --- | ---: | ---: |
| A | 99.0931% | 98.6022% |
| B | 89.3445% | 85.7371% |
| C | 98.9043% | 98.2607% |
| D | 91.8288% | 88.4705% |

## 本批支持的判断

1. **本设置下nonzero标签优于top-k标签。** 普通pos-weighted BCE下，B−A的ΔNLL差为WikiText +0.522360、C4 +0.845248；加入importance后，D−C仍为+0.202722、+0.416493。
2. **importance对top-k有明显改善，但未追上nonzero。** D−B的ΔNLL差为−0.317110、−0.423394；对nonzero，C−A则是+0.002529、+0.005360，没有观察到收益。
3. **A在两个域均最好。** 保留约30% MLP神经元时，PPL相对dense增加约1.64%（WikiText）和3.65%（C4）。这不是实测推理加速；当前仍以hooks验证稀疏质量。

这些是固定预算下的单种子观测，不是显著性结论。尚不能推广到其他模型、训练量、种子、k或C4训练；也不能据此宣称整个480矩阵的结论。当前best均出现在训练终点，不构成延长冻结训练预算的授权。历史小样本/其他k实验条件不同，不直接混为同一对照。

## 执行与实测成本

- 用户中止最初普通后台作业后，要求长跑使用screen和cron。先核验A第0层已完成、B第0层第1408步恢复点有效，再用`--resume`继续；不重写已完成结果。
- screen会话：`opt_first4_20261104_1440`。启动14:43:55，正常退出16:20:52（Asia/Shanghai），约**97分钟**。执行器事件区间14:44:08–16:20:51，**96.72分钟**。
- 重启后的收集/训练至最后层结束约**34.21分钟**；随后评估及最终收尾约**62.51分钟**。前一次被用户中止的运行不计入这96.72分钟；从最初execution_start到最终execution_end的跨度106.48分钟包含中止和手动暂停，不能当纯计算耗时。
- 单卡CUDA reserved峰值**2.316GiB**，主进程RSS高水位**2.239GiB**；进程树RSS只做边界采样，不将其冒充连续监控峰值。
- 最终运行目录去重硬链接后的文件逻辑大小约**2.874GiB**、3973个文件inode；不是运行期raw cache峰值，也不含复用token池及诊断目录。结束时磁盘剩余约3.94TB。
- 实际crontab每15分钟记录进度；完成后仅移除本次cron条目，会话提醒也已删除。训练进程结束，GPU空闲；其他screen会话未改动。
- 本批耗时位于原1.2–2.4小时预算内。它没有重新验证其他模型的完整成本，也不等于全矩阵端到端提速测量。

## 原始证据

- [运行manifest](<../outputs/opt_predictor_factorial_v1/experiment_first_20261104_61d49b3f/run_manifest.json>)与[完整矩阵进度](<../outputs/opt_predictor_factorial_v1/experiment_first_20261104_61d49b3f/progress.json>)：正式完成4/480，48/11040层任务，0失败。
- [逐项结果CSV](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/first_batch_results.csv>)：16行，含各项原始summary路径。
- [汇总及核验JSON](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/first_batch_results.json>)、[核验日志](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/first_batch_verification.log>)与[只读汇总脚本](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/summarize_first_batch.py>)。
- [screen执行日志](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/first_batch_screen_20261104_1440.log>)、[cron进度日志](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/first_batch_screen_20261104_1440.progress.jsonl>)与[退出码](<../outputs/opt_predictor_factorial/recovery_diagnostics/recovery_20261104_delivery/first_batch_screen_20261104_1440.exit>)。

下一步优先补同设置的另外两个配对种子，再决定扩展顺序；这是建议，不代表本次已获余下476项的运行授权。
