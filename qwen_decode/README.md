# Qwen 规划耗时与同卡对照

两种入口都使用既有的 [π0.5 加载和权重校验优化](../speedup/README.md)，并沿用原来的 BF16 权重、采样种子、提示词、memory 快照及上下文上限。下面命令在项目根目录运行，每次独立实验选择一个新的输出目录。

## 只需评测机器人能否完成任务

用模拟器第一次确认成功的物理动作结束规划。启用条件是当次 Qwen 只调用了一个物理工具，且该工具新提交的环境状态和工具返回均为 `terminated=true, truncated=false`。记录完本次动作、工具返回和状态后结束规划。转录中的 `finish.source` 会记录 `host_native_termination`。模型仍参与此前的每一次决策。未达标的回合继续执行原流程和预算。

```bash
planner='Harness VLA/context_limit_retry/reproduction/.venv-planner/bin/python'
"$planner" -u -B qwen_terminal/run_native.py --arm 3 --suite libero_object_task \
  --task 2 --seed 5 --master-seed 20261128 --gpu 4 --repeats 1 --output /tmp/rsivla-native-arm3
"$planner" -B qwen_terminal/verify.py speedup/validation/arm3 /tmp/rsivla-native-arm3 \
  --output /tmp/rsivla-native-arm3/against-eager.json
```

终止比较报告中的 `through_first_native_success_inclusive` 覆盖触发成功的那次模型回复、工具返回和原生状态。任务成功后的 Qwen 审计文字及模型主动调用的 `finish` 会省去。环境保存状态、画面、原生评分和按实际动作写出的操作配方。此次对照使用冻结的场前 memory。

方案三 `libero_object_task` 的任务 2、场景种子 5 在 GPU 4 上独立复测，从 447.467 秒降到 351.732 秒。两次均由第 24 次 Qwen 调用的 `release` 在原生第 10 步达成目标。前 24 次 Qwen 请求与回复、8 次 π0.5 调用、动作轨迹和两种 RSI 反思输入一致。旧回合最后两次回复共生成了 1,211 个 token，耗时 88 秒。[原生成功对照报告](../qwen_terminal/validation/arm3/against-speedup.json)

## 旧实验里有多少时间花在成功之后

在方案三和四各 200 场旧记录中，把终止条件离线应用到已保存的工具返回和原生状态，分别有 150/152 和 154/158 个成功回合能定位到符合条件的调用。其余 6 个成功回合缺少可匹配的工具消息。90 个失败回合均未触发。下表只累计能够匹配的回合，以成功工具返回到最后一次 Qwen 回复为计时区间。[逐场计时数据](../Harness%20VLA/方案三四-200场逐回合耗时分解.csv)

| 方案 | 可定位的成功回合 | 成功后平均耗时 | 这些回合累计耗时 |
| --- | ---: | ---: | ---: |
| 三，任务级 RSI | 150 | 101.0 秒 | 4.21 小时 |
| 四，动作级 RSI | 154 | 105.2 秒 | 4.50 小时 |

合计 8.71 小时，约占 400 个回合总用时的 10.8%。这是各回合的耗时之和。多卡并行时，整批能提早多久还取决于每张卡的任务分配。

## 实验性 CUDA Graph 解码

这个入口用 CUDA Graph 执行单序列逐 token 解码，首次处理提示词仍使用原执行方式。同卡方案四的第 7 个请求使用了相同的请求内容和种子，模型返回的文字已经发生变化。需要复现完整 Qwen 回复时使用 [原来的加速入口](../speedup/README.md)。

下面的命令用于研究后端差异。验证器会检查实际服务配置、图捕获成功的日志，以及两边完整的 Qwen 请求和回复、π0.5 和 SAM3 输入输出、原生动作、画面、终局及适用的方案五触发记录。

```bash
planner='Harness VLA/context_limit_retry/reproduction/.venv-planner/bin/python'
"$planner" -u -B qwen_decode/run_graph.py --arm 4 --suite libero_object_lan \
  --task 9 --seed 5 --master-seed 20261128 --gpu 6 --repeats 1 --output /tmp/rsivla-graph-arm4
"$planner" -B qwen_decode/compare_graph.py speedup/validation/arm4 /tmp/rsivla-graph-arm4
```

结果写入输出目录的 `against-eager.json`。其中 `episode_wall_s` 从回合启动计到评分完成，包含服务启动。`seconds_tool_result_to_next_model_response` 加总上一个工具返回到下一次模型回复的时间，含客户端、输入处理和解码，首个请求另计。

| 同卡实跑 | 输入和回复均一致的计时区间 | 原解码 → CUDA Graph | 首次回复分歧 | 原生动作数 |
| --- | --- | ---: | ---: | ---: |
| [方案四](validation/arm4/against-eager.json) | 第 2–6 次 Qwen 回复 | 43 → 27 秒 | 第 7 次 | 14 → 12 |
| [方案五](validation/arm5/against-eager.json) | 第 2–16 次 Qwen 回复 | 134 → 83 秒 | 第 17 次 | 9 → 11 |

两场对照的双方最终都成功。首次分歧之后，模型选择的动作和完成任务的工作量发生变化，因此按共同前缀比较解码带来的耗时差异。两份逐步复现报告均判为 `different`。
