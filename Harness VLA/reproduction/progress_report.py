"""Write the paired evaluation's human-readable progress alongside its JSON."""

from datetime import datetime
from zoneinfo import ZoneInfo


def write_progress_report(root, report):
    updated = datetime.fromisoformat(report["updated_utc"]).astimezone(ZoneInfo("Asia/Singapore"))
    n = report["matched_pairs"]
    total = report["scheduled_pairs"]
    phase = "已暂停" if report["paused"] else "已完成" if n == total else "进行中"
    lines = [
        "# LIBERO-Pro 配对评测", "",
        f"{updated:%Y-%m-%d %H:%M:%S} 新加坡时间 · {phase} · 已配对 **{n}/{total}**", "",
        "两组使用相同的 π0.5 权重。每个案例的任务指令和初始相机图像均匹配后计入成功率。差值为 Harness 成功率减去直接 π0.5 成功率。", "",
        "| 任务 | 已配对 / 计划 | 直接 π0.5 | Qwen Harness | 差值 | 仅 π0.5 成功 | 仅 Harness 成功 | 两者成功 | 两者失败 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in [("全部", report), *report["by_suite"].items()]:
        count = row["matched_pairs"]
        wins = row["successes"]
        outcomes = row["paired_outcomes"]
        rates = [f"{wins[k]}/{count} ({100*wins[k]/count:.1f}%)" if count else "—" for k in ("pi05", "qwen")]
        delta = f"{100*(wins['qwen']-wins['pi05'])/count:+.1f} 个百分点" if count else "—"
        lines.append(f"| {name} | {count}/{row['scheduled_pairs']} | {rates[0]} | {rates[1]} | {delta} | "
                     f"{outcomes['pi05']} | {outcomes['qwen']} | {outcomes['both']} | {outcomes['neither']} |")
    if report["paused"]:
        lines.extend(["", f"暂停原因：{report['paused']}"])
    if report["active"]:
        lines.extend(["", "## 正在运行", "", "| GPU | 方法 | 任务组 | 任务编号 | 种子 |", "| ---: | --- | --- | ---: | ---: |"])
        for job in report["active"]:
            lines.append(f"| {job['gpu']} | {job['method']} | {job['suite']} | {job['task']} | {job['seed']} |")
    times = report["median_arm_wall_s"]
    if all(times[k] is not None for k in ("pi05", "qwen")):
        lines.extend(["", f"已配对案例的单次运行中位耗时为直接 π0.5 {times['pi05']/60:.1f} 分钟，"
                      f"Qwen Harness {times['qwen']/60:.1f} 分钟，包含模型启动。"])
    lines.extend(["", "每个案例的结果、初始图像摘要和运行目录见 [progress.json](progress.json)。", ""])
    temp = root / ".progress.md.tmp"
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(root / "progress.md")
