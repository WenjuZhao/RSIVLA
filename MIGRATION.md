# 迁移这个项目

源码、评测结果、经验库和历史汇总在 main 分支。体积较大的原目录归档在 [迁移附件](https://github.com/WenjuZhao/RSIVLA/releases/tag/migration-20261208)。

在克隆后的仓库根目录执行以下命令，校验并还原附件。

```bash
gh release download migration-20261208 --repo WenjuZhao/RSIVLA --dir /tmp/rsivla-restore
(cd /tmp/rsivla-restore && sha256sum -c SHA256SUMS)
tar --zstd -xf /tmp/rsivla-restore/runtime.tar.zst
tar --zstd -xf /tmp/rsivla-restore/validation.tar.zst
```

runtime 包含 reproduction 下的三个虚拟环境和 .vla-runtime。validation 包含 reproducible、speedup、qwen_decode、qwen_terminal 的 validation 和 Harness VLA/context_retry/runs。RPent 以工作树文件收录，来源提交为 cfd6a3ad8be4d155b6b5a6a0fc671ab0d3350ab7。本机 Git 元数据、工具缓存和 Python 字节码缓存未纳入迁移。

软链接保留原地址。外部模型、数据集、RSI 实现、VLA_Tra 解释器和 /shared/ssd/wjzh/RSIVLA 上的实验归档需要在新机器挂载或另行迁移。虚拟环境含绝对路径，在不同系统或路径上可能需要按项目设置脚本重建。
