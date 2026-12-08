# 保持推理轨迹的提速评测

`run_fast.py` 复用原有的场景、模型、采样种子、精度和计分器。它缓存本机已验证权重文件的 SHA-256，文件集合或身份发生变化时重新读取对应内容。首次校验需要完整读取权重，后续相同权重可复用校验结果。

在 Qwen 方案中，第一次真正使用 π0.5 时，加载器在当前回合的私有 Linux 内存文件中保存一份刚构造好的 CPU 模型，约占 7.5 GB 主机内存。25 秒没有调用时，原来的 GPU worker 退出并保存随机数状态。下一次抓取使用新的 GPU worker，从只读内存快照恢复模型和原来的随机数状态。回合结束时快照随进程释放。主机或 cgroup 可用内存不足时，加载器沿用原来的冷加载路径。单场只调用一次 π0.5 时，快照会增加少量开销。

例如，用同一张卡、同一场景与已归档的方案四做逐步对照。在项目根目录执行，输出目录使用新路径。

```bash
'Harness VLA/context_limit_retry/reproduction/.venv-planner/bin/python' -u -B speedup/run_fast.py \
  --arm 4 --suite libero_object_lan --task 9 --seed 5 --master-seed 20261128 \
  --gpu 6 --repeats 1 --output /tmp/rsivla-fast-arm4-check \
  --against reproducible/validation/confirmed/arm4
```

`--preflight-only` 只加速权重校验，直接 π0.5 方案自动使用此方式。`--against` 指定原版归档，必须来自同一设备和同一场景。默认重复次数沿用原入口设置的两次；上例选择一次独立加速运行并与原版对照。

查看 `against-original.json`。只有两端的实际 Qwen 请求和返回、π0.5 与 SAM3 调用、原生动作、状态、画面、memory、触发记录和终局（按方案适用）都一致，才会得到 `match`。报告分别记录性能适配代码的哈希、原版与加速版每次回合耗时。启动前的权重校验单独计时。统一的 1,200 秒墙钟看门狗仍可能使慢回合超时，超时按未验证处理。每个结论仅覆盖实际对照过的场景和采样种子。
