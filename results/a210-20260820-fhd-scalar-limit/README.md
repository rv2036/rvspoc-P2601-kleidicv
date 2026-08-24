<!--
SPDX-FileCopyrightText: 2026 P2601 contributors

SPDX-License-Identifier: Apache-2.0
-->

# A210 FHD scalar 运行上限记录

状态：`PARTIAL_RUNTIME_LIMIT`，不是 benchmark 结论，也不进入 aggregate/median。

- 输入：1280×720；`--benchmark_min_time=0.2s`；每项 3 次重复。
- 构建：`-march=rv64gc -mabi=lp64d`、`KLEIDICV_ENABLE_RVV=OFF`；反汇编 `vsetvli=0`。
- 已完成：140 个 mean 项；随后在第 141 项附近的纯 scalar 15×15×4ch Gaussian 长测量上达到本轮运行上限，按精确 PID 停止。
- 原始 partial 日志：[`benchmark-scalar-r1.log`](benchmark-scalar-r1.log)。
- 完整可比较结果：见 [`../a210-20260820-full-benchmark-final/`](../a210-20260820-full-benchmark-final/)，其输入为 320×180，三轮 scalar/RVV 各 371 项。

该记录用于说明为什么最终主 benchmark 采用较小输入完成全量复核；不能把低分辨率 aggregate 外推为 FHD 官方成绩。
