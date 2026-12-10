# 从一层 MLP 读 Mirage Persistent Kernel

本笔记基于上游 `mpk@12b0502caffe35a97fbb54616843bc1b644a7aff`。先分开两件事：[早期 Mirage](https://arxiv.org/abs/2405.05751) 在多层图上搜索等价实现；[MPK 论文](https://www.usenix.org/conference/osdi26/presentation/cheng) 研究如何让跨算子的细粒度任务在 GPU 上运行。即便限定到 MPK，也不能把所有实现都解释成同一个动态调度器。

## 两条源码路径

- **运行时派发。** 从 [PersistentKernel.compile](../../../../../python/mirage/mpk/persistent_kernel.py) 的 generate_task_graph 跟到 [runtime.cc](../../../../../src/kernel/runtime.cc)：生产者任务累计触发事件，事件描述符指定后继任务范围。看[设备端启动分支](../../../../../include/mirage/persistent_kernel/persistent_kernel.cuh)时要区分合并启动和拆分 worker/scheduler 的模式，不能仅凭“megakernel”推断一条运行轨迹有几次 launch。
- **静态队列。** [GLM dense MLP](../../../../../demo/glm53_model/dense_mlp.py) 明确列出 gate/up GEMM → SiLU × up → 量化 → down GEMM，再到通信与残差。[StaticMegakernel](../../../../../python/mirage/mpk/static_megakernel.py) 和 [static_schedule.py](../../../../../python/mirage/mpk/static_schedule.py) 把每个 SM 的任务次序写进计划；提前定好次序不代表数据或跨卡依赖就消失了。

## 最便宜的可复查证据

在仓库根目录执行 `python3 -B tests/python/test_static_twoshot_order.py`。上述版本在 CPU 上输出 `21 checks OK`，不需要编译 CUDA。关键反例：每张模拟 GPU 单独看都能执行，但调换一张卡上两个 reader 的顺序，two-shot 的跨卡等待就构成环；去掉对应的 two-shot 等待，这个反例不再被判成环。这是对**计划检查器**的观测，不是实卡死锁复现，更不是性能数据。

下一步只取上面 dense MLP 的一条 producer–consumer 边：选定 token 数、TP 和具体 tile，画出 producer 写哪块、consumer 读哪块、靠哪个计数器放行。先判明消费者是否必须等待整层；只有确认了局部就绪的机制，再用设备 trace 判定是否真的重叠。不要把可能的并行性当作已测加速。
