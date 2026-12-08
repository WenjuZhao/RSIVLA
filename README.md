# VLA Harness 评测

[四套方案与从零学习的本次复跑](four_arm/README.md) 包含 200 个配对场景的方案定义、计分口径和运行命令。[旧逐场成绩](four_arm/historical/results.csv) 和 [新批次进度](four_arm/results/online_20261128/progress.json) 可分别查阅。

正式比较的五个方案共用配对场景，各自运行。方案三积累自己的任务级经验，方案四积累自己的动作级经验，[方案五](five_arm_self/README.md) 从自己的同一条轨迹分别提取这两类经验。三个 RSI 方案都从空库开始。

历史方案五的 **141/200** 使用了方案三、四提供的场前经验，另列为外部经验实验。[历史统计](scheme5/results/progress.json)

[固定输入的单场复现](reproducible/README.md) 默认做两次实跑，适用于核对给定场前快照下的模型调用和原生轨迹。

[提速评测入口](speedup/README.md) 可复用已校验的权重摘要和回合内的 π0.5 CPU 快照。使用 `--against` 可以对照同卡的原版归档核验推理和动作。

[Qwen 规划耗时与同卡对照](qwen_decode/README.md) 说明如何在模拟器首次确认成功后收尾，以及如何独立检验解码后端对完整回复的影响。
