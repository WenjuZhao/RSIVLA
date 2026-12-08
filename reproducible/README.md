# VLA 单场复现

这个入口用于给定场前快照的单场复现。`--arm 5` 的历史默认输入来自方案三、四当时留下的快照。五个方案各自从零学习的正式评测请使用 [方案一至四的批次入口](../four_arm/README.md) 和 [方案五的独立入口](../five_arm_self/README.md)。

从项目根目录运行以下命令。默认连续启动两个独立的回合，使用同一张空闲物理 GPU，每次重新启动模拟器和模型服务。

```bash
'Harness VLA/context_limit_retry/reproduction/.venv-planner/bin/python' -B reproducible/run.py \
  --arm 5 --suite libero_object_task --task 8 --seed 7 \
  --master-seed 20261128 --gpu 7 --output /tmp/my-rsivla-check
```

`--arm` 的 1–5 分别对应直接 π0.5、Qwen Harness、任务级 RSI、动作级 RSI 和动作优先的方案五。`--seed` 控制 LIBERO 场景，`--master-seed` 控制各模型的随机序列。不同方案使用相同的主种子时，场景相同、序号相同的 Qwen 请求使用同一个采样种子。原有 200 场的 RSI 方案默认读取当时该场开始前的 memory 快照。新场景可用 `--bank` 提供同格式的快照。

每次评测使用新的归档目录。相同场景在固定的工作路径执行，以使模型看到的路径一致。每个独立回合的 `protocol.json` 记录模型文件的内容摘要、代码、运行库、设备、两个种子、memory 摘要与预算。每场沿用 100 轮 Qwen 和 10,000 个模拟步的预算。墙钟看门狗默认 1,200 秒，触发后该次标为未验证。

`status.json` 中的 `verified: true` 表示本次归档的独立复跑通过了逐项比对。比对内容包括初始画面、完整 Qwen 请求与决策摘要、实际 π0.5 和 SAM3 调用、各步原生状态及动作、任务级提示和最终判定。`comparison-2.json` 给出两次回合的请求数、动作数和首处分歧。使用以下命令可重新验收已归档的一对回合。

```bash
python3 reproducible/compare.py /tmp/my-rsivla-check/run-1 /tmp/my-rsivla-check/run-2
```

历史单次成绩保存在原实验目录。固定历史 memory 快照用于重现该场的决策输入，重新生成整条跨场学习过程需要另外验证每轮反思和快照提交顺序。单次运行可用 `--repeats 1`，其归档只记录观测结果。统计跨种子的成功率时，保留配对关系，另列超时和未通过复现验收的样本。

如果设备被占用或服务中断，修复后使用同一组参数、同一个输出目录并加上 `--resume`。恢复前会重新校验协议和已有回合，保留未完成尝试。每个结果目录应按原始归档保留，以便复核。
