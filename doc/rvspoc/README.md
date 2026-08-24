<!--
SPDX-FileCopyrightText: 2026 P2601 contributors

SPDX-License-Identifier: Apache-2.0
-->

# P2601 RVV 提交前交付包

本目录只负责提交前准备，不执行 `git commit`、`git push`、官方 Issue 评论或其他提交动作。

当前状态：代码已完成 A210 实机验证，处于 `PRE-SUBMISSION`，等待人工审阅和最终提交授权。

## 使用顺序

1. 阅读[提交前清单](pre-submission-checklist.md)，确认没有未解释的红项。
2. 按[复现流程](reproduce-a210.md)预约并连接 A210；不要把 `board-01-<slot-id>` 当作板卡主机名。
3. 在 A210 上运行 `scripts/rvspoc_a210_validate.sh`，保存输出报告。
4. 在 Windows 控制面运行 `scripts/rvspoc_prepare_submission.sh`，生成当前工作树归档和 SHA-256 清单。
5. 审阅归档内容、敏感信息扫描和 `git diff`；完成后再由负责人决定是否提交。

## 当前已验证结果

- A210 原生 `rv64gcv` 编译成功，工具链为 GCC 14.2、CMake 3.31.6；scalar 基线另以 `KLEIDICV_ENABLE_RVV=OFF` 和 `vsetvli=0` 验收。
- 3 个此前失败的 API 用例已修复并通过。
- 11 组 RVV smoke 全部通过。
- API 测试在排除板卡无法承受的超大内存用例后：4496 项运行，4479 项通过，17 项按测试框架跳过。
- OpenCV 4.13 conformity 在 A210 上完成 644/644，0 失败，manager 返回码为 0。
- 当前源码三轮 A210 benchmark 在 320×180 完成 371/371 成对用例；aggregate 为 21.251x、22.693x、20.121x，低于 0.98x 的慢点为 45、42、43。1280×720 正确 scalar partial 运行上限另行记录，不能外推低分辨率结果。
- 当前工作区保留与赛题直接相关的核心实现、测试、构建适配、文档和复现脚本；归档脚本会按 manifest 逐项列出。

项目内 `results/` 保存已脱敏的摘要、原始日志、元数据和哈希；本地 A210 报告另作完整交接凭据。不要把包含个人账号、SSH 路径或临时板卡路径的未脱敏日志提交到公开仓库。

## 相关文件

- [验收报告](validation-report.md)：结果、基线、限制和证据摘要。
- [A210 benchmark 摘要](../../results/a210-20260820-full-benchmark-final/summary.md)：当前源码三轮完整 scalar/RVV 原始数据及慢点统计。
- [A210 OpenCV conformity 摘要](../../results/a210-20260820-conformity/summary.md)：644 项 manager/subordinate 对照结果和根因记录。
- [提交前清单](pre-submission-checklist.md)：代码、测试、性能、安全和交接检查。
- [A210 复现流程](reproduce-a210.md)：预约、连接、构建、测试、保存和清理。
- [AI 使用披露](ai-disclosure.md)：使用方式、参与占比和人工复核范围。
- [`rvspoc_a210_validate.sh`](../../scripts/rvspoc_a210_validate.sh)：板端可重复验证脚本。
- [`rvspoc_a210_benchmark.sh`](../../scripts/rvspoc_a210_benchmark.sh)：scalar/RVV 三轮交错 benchmark 驱动。
- [`rvspoc_compare_a210_benchmark.py`](../../scripts/rvspoc_compare_a210_benchmark.py)：完整 benchmark 名称解析和慢点统计。
- [`rvspoc_prepare_submission.sh`](../../scripts/rvspoc_prepare_submission.sh)：当前工作树归档和敏感信息预检脚本。

## 官方规则

A210 是验证和性能测试环境；任期结束会重置板卡，结果必须在结束前保存回本地。[官方预约使用指南](https://github.com/shiptux/rvspoc-board-queue/blob/main/README.md)
