<!--
SPDX-FileCopyrightText: 2026 P2601 contributors

SPDX-License-Identifier: Apache-2.0
-->

# P2601 可复现实验结果

本目录只保存当前提交前工作树对应的、已脱敏的 A210 证据摘要、原始日志、元数据和 SHA-256。历史实验仍在工作区外的结果目录中保留，不在本目录覆盖或改写。

## 当前轮次

- `a210-20260820-conformity/`：OpenCV 4.13.0 对照，manager/subordinate 原始日志和 644/644 摘要。
- `a210-20260820-full-benchmark-final/`：当前源码三轮、371 项 scalar/RVV 成对 benchmark，含原始日志、比较结果和环境元数据。

## 复现约束

结果来自 A210 `riscv64` 真机；当前完整成对 benchmark 输入为 320×180，1280×720 正确 scalar 运行上限另存为 `a210-20260820-fhd-scalar-limit/`；scalar 使用 `rv64gc/lp64d`，RVV 使用 `rv64gcv/lp64d`；Google Benchmark 为 v1.9.2，最小时间 0.2 秒、每项 3 次重复。结果用于提交前复核，不代表官方评分或排名。

原始日志仅作为证据，不应手工编辑；如需更正，新增日期/轮次目录并在摘要中说明。
