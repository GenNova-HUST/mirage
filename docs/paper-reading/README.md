# Mirage 共读：从依赖图到融合代码

[中文 Beamer（11 页）](mirage.pdf) · [可编辑 TeX](mirage.tex) · 源码基线：上游 `mpk@12b0502`。

**先分清两份输出。** 自定义算子的 CUDA 决定一次任务里怎么计算、搬运和写回；任务图决定何时可读哪一片、由谁通知谁。[Mirage 论文 §4–6](https://www.usenix.org/system/files/osdi25-wu-mengdi.pdf) 讲搜索、验等和优化；[MPK 论文 §4.1–4.2](https://www.usenix.org/system/files/osdi26-cheng.pdf) 分别讲建 tGraph 和生成任务体。后者描述的任务体生成流程是「参考 PyTorch → 搜索 block 图 → CUDA」，不能据此推断当前分支的每个任务注册器都会运行这套搜索。

| 页 | 核查什么 | 最短源码路径 |
| --- | --- | --- |
| 2 | LoRA 的候选动作是谁给的？ | [示例](../../demo/demo_lora.py) 选配置 → [search_c](../../src/search/search_c.cc) 开开关 → [DimStrategy](../../src/search/dim_strategy.cc) 加候选 → [create_op](../../src/search/op_utils.cc) 构造两次 concat 再 matmul。 |
| 3 | 谁选参数和候选图？ | [generate_next_operator](../../src/search/search.cc) 枚举算子、输入、grid、分片映射与循环；[superoptimize](../../python/mirage/kernel.py) 在 CUDA 后端未命中时编译并计时。 |
| 4–5 | 一条依赖如何变成代码？ | [resolve_tb_fusion](../../src/transpiler/resolve_tb_fusion.cc) 数消费者并建链 → [transpiler_tb](../../src/transpiler/transpiler_tb.cc) 的 ElementBinary 路径拼出尾处理类型 → [epilogues.h](../../include/mirage/transpiler/runtime/threadblock/epilogues.h) 先执行 SiLU 再转交 Store。另见[上游后端设计](../transpiler/transpiler.md)。 |
| 6–7 | 一个读区要等哪些写者？ | [build_annotated_graph](../../src/kernel/annotated_graph.cc) 的 last_writers、bbox 相交/扣除和每维 GCD → [dfs_create_events_add_tasks](../../src/kernel/runtime.cc) 将生产者和消费者块区间编码成阈值与任务范围。 |
| 8–9 | 模板调用从哪儿来？ | [rmsnorm_linear_layer 和 compile](../../python/mirage/mpk/persistent_kernel.py) → [register_rmsnorm_linear_task](../../src/kernel/task_register.cc) → [设备端实现](../../include/mirage/persistent_kernel/tasks/ampere/norm_linear.cuh)。导出时可分别看每个 rank 的 CUDA 和 JSON。 |

**一份可直接打开的中间产物。** [上游 LoRA 搜索存档](../../demo/checkpoint_lora.json) 的 `generated_graphs` 共三项：原图和两张带 block 子图的候选，后两者含有两次拼接；`best_graph` 是 null。这是仓库已有的历史搜索结果，不是本次重新搜索或测速的产物。注意本版本 [check_range 两个重载](../../src/search/range_propagation/irange.cc) 都直接返回 true，不能把搜索代码中的调用点当成该剪枝正在生效的证据；它也不是 MPK 的窗口依赖分析。

**专题（第 10–11 页）：FlashAttention 的“发现”到哪一步？** 顺读[朴素输入图](../../demo/demo_group_query_attention.py)、[attention 搜索配置](../../src/search/config.cc)、[维度候选](../../src/search/dim_strategy.cc)、[保存的 batch 1 图](../../benchmark/saved_mugraphs/gqa_bs1.json)（零基索引 8）。这个候选第一阶段沿 KV 切成 8 份，每份循环 4 次、每次 128 个位置；第二阶段汇总再除。不要把它当作单内核 FlashAttention 或测速赢家。对照[转译器的可选重写](../../src/transpiler/transpile.cc)、[手写参考图及开关](../../demo/reference_mugraphs/group_query_attention_online.py)、[设计讨论](https://github.com/mirage-project/mirage/issues/210)和[实现 PR](https://github.com/mirage-project/mirage/pull/220)：滚动最大值和累积量重缩放在这条路径是后端规则。存档不是一条从空缓存开始的搜索轨迹，也不能据它断言论文每次计时使用了该开关。

**重建。** 在此目录运行 `tectonic mirage.tex`（Hiragino Sans GB 或 Noto Sans CJK SC）。第 4 页的类型和第 7 页的事件是按对应实现推演，不是本次 CUDA 编译日志或实卡轨迹。
