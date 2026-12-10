# Mirage 共读：算子边界是给谁用的？

[打开 11 页中文讲义](mirage.pdf) · [编辑 Beamer](mirage.tex)

这是 GenNova fork 的读书笔记，按两篇 USENIX 定稿组织。先问一个子图**可以怎样改写**，再问整个模型的任务**何时可以开始**。两篇并非互不相干：MPK 论文 §4 在为单个任务生成实现时也借用 superoptimization；但优化某个任务，不能替代推导跨任务的数据依赖。

| 讲义 | 对照原文 | 读完试着回答 |
| --- | --- | --- |
| 2–6 | [Wu 等，OSDI 2025](https://www.usenix.org/system/files/osdi25-wu-mengdi.pdf)：图 9 → §3–5 → 表 5、图 11 | 把块矩阵乘展开，哪个中间结果必须存在，哪个 kernel 不必存在？为什么剪枝成功还不等于结果正确？ |
| 7–9 | [Cheng 等，OSDI 2026](https://www.usenix.org/system/files/osdi26-cheng.pdf)：图 5 → 图 7–8 → 图 13、图 9 | 两张卡各有两片输出，归约第 0 片时哪些生产者可以还没完成？怎样排除“只是少发 kernel”的解释？ |
| 10–11 | [GLM dense MLP](../../demo/glm53_model/dense_mlp.py) 的静态路径 | 若激活任务从 64 改成 128 个特征，哪个片计数器会变成新增依赖？ |

**从讲义转到源码。** 上游代码锚点为 `mpk@12b0502`。[LoRA 示例](../../demo/demo_lora.py) 给出未改写的图并调用搜索器；它采用行向量，公式与论文互为转置。MPK 论文里的事件派发可从 [runtime.cc](../../src/kernel/runtime.cc) 读；讲义第 10 页讲的是另一条静态队列路径。沿 [GEMM 写入与通知](../../include/mirage/static_megakernel/tasks/scaled_gemm_tile.cuh) 找到按 128 行分块的计数器，再看 [SiLU 的等待与读取](../../include/mirage/static_megakernel/tasks/silu_and_mul.cuh)：比较默认 64-feature 特例和通用路径的等待范围。源码支持依赖判断，不是运行时间线。

**重建。** 在本目录执行 `tectonic mirage.tex`；中文字体使用 Hiragino Sans GB 或 Noto Sans CJK SC。PDF 中的论文署名可以点击。实验数字来自原文，本次共读没有重跑 GPU benchmark。
