<!--
SPDX-FileCopyrightText: 2026 P2601 contributors

SPDX-License-Identifier: Apache-2.0
-->

# P2601 RVV A210 验收报告

状态：`PRE-SUBMISSION`。本报告不代表已经提交官方仓库。

## 验收范围

- 分支：`p2601-rvv-26.03`
- 工作树基点 HEAD：`624fefc perf(filters): preserve RVV rounding in constant gaussian fastpath`
- 验证源码：上述 HEAD 加当前工作树未提交改动；归档 manifest 保存完整状态清单。
- A/B 对比基线：`136d59b fix(rvv): decode odd-sized I420 chroma planes`
- 目标：A210、`riscv64`、RVV、`rv64gcv/lp64d`
- 验收原则：核心实现只做必要改动；Windows 只作控制面；不在 K1 上改环境。

## A210 实机结果

| 项目 | 结果 |
| --- | --- |
| SSH 三层跳板验收 | 通过，`hostname / id -un / uname -m` 返回板卡、账号和 `riscv64` |
| 原生库编译 | 通过，GCC 14.2、CMake 3.31.6 |
| RVV smoke | 11/11 通过 |
| 重点回归用例 | Gaussian、WarpPerspective、I420 奇数尺寸均通过 |
| API 测试 | 4496 项运行，4479 通过，17 项测试框架跳过 |
| 提交前验证脚本闭环 | 通过；脚本在 A210 完整执行配置、编译、RVV smoke 和 API 测试，并输出 `RVSPOC_A210_VALIDATION_OK` |
| OpenCV 4.13 conformity | 644 项对照用例，644 通过，0 失败；manager 返回码 0；日志 SHA-256 `708f05a65940668f98224526b68819ce44117acdeb471bbb27aef9adcc6d1f5d` |
| A210 完整 benchmark | 320×180，scalar/RVV 各三轮、每轮 371/371；aggregate 21.251x / 22.693x / 20.121x，中位数 3.876x / 3.923x / 3.851x；低于 0.98x 的慢点 45 / 42 / 43 |
| 远端临时文件清理 | 已完成 |

API 测试使用以下资源过滤器：

```text
-*CornerCasesLargeLoad:*BigSourceImage*
```

这两类用例会申请约 8–17 GiB 内存，超过 A210 可用内存；它们被记录为资源限制，不能表述为“通过”。除此之外的 API 测试没有遗留功能失败。

## 本轮修复摘要

### Gaussian RVV 边界精度

RVV 分离路径的内部计算使用 `float`，而标量参考路径在边界使用 `double` 直接卷积。现在边界像素沿用参考语义，内部像素继续使用 RVV 路径，避免用全量标量化换取正确性。

### WarpPerspective 坐标饱和

双线性 RVV 路径对极端坐标做 `int32` 转换后，原先的 `-1/+1` 可能回绕。现在沿用同文件已有的饱和模式，避免负极值错误落到右边界。

### I420 奇数尺寸参考

实现已经采用奇数宽高的 ceil chroma 布局；API 测试参考同步使用该布局。实现没有回退到旧的 floor 布局。

### OpenCV wrapper 与边界语义

FetchContent 的 CRLF 补丁使用已修正为 `patch --binary`；`rvv_hal` 在包装工程中的 include 路径已指向实际 `OpenCV_SOURCE_DIR`。独立 KleidiCV API 保持 NaN→0，OpenCV HAL 仅在适配层按 OpenCV 规则将 NaN 修正为饱和上界；float32 scale 的 RVV 路径使用 FMA 与 OpenCV 参考保持舍入一致。最终 conformity 证据见 [`a210-20260820-conformity/summary.md`](../../results/a210-20260820-conformity/summary.md)。

### Benchmark 基线门禁

第一次 scalar 构建仅改了 `-march=rv64gc`，遗漏 `KLEIDICV_ENABLE_RVV=OFF`；A210 的 RISC-V CMake 默认会打开 RVV，反汇编发现 750 个 `vsetvli`，该批数据已废弃。修正后 CMakeCache 为 `OFF`、scalar `vsetvli=0`、RVV `vsetvli=1187`，并将这项检查固化进 benchmark 驱动，防止以后再次把 RVV 二进制当 scalar 基线。

## 性能与基线

在同一 A210 上与父提交进行确定性输出和抽样计时对比：

- Gaussian 常量图 7x7：当前约 0 ms，父提交约 30 ms。
- Gaussian 常量图 21x21、4 通道：当前约 3 ms，父提交约 100 ms。
- 非常量 Gaussian、median、dilate 的抽样输出校验和一致，计时没有观察到回归。

这些是单板、单次抽样，不是官方评分；正式性能结论应以固定图像、固定频率和多轮统计为准。

A210 完整 benchmark 的原始日志、哈希和慢点列表见 [`results/a210-20260820-full-benchmark-final/summary.md`](../../results/a210-20260820-full-benchmark-final/summary.md)。该主结果使用 320×180；1280×720 正确 scalar 在 15×15×4ch Gaussian 附近达到运行上限，partial 证据见 [`results/a210-20260820-fhd-scalar-limit/README.md`](../../results/a210-20260820-fhd-scalar-limit/README.md)。A210 aggregate 仅作同板对照，YUV/merge/exp 等族群的慢点必须如实保留，不能把低分辨率或 K1 结果外推到 FHD 官方成绩。

## 空间与环境

最近一次清理后 A210 状态：

- `/`：约 17 GiB 可用。
- `/tmp`：约 3.7 GiB 可用。
- `/home`：约 1.9 MiB 可用；为板上原有其他用户文件，未修改、未删除。
- 本轮源码、构建目录、测试日志和临时归档已从板端删除。

## 本地交付包

- 归档：`build/rvspoc-pre-submit/kleidicv-pre-submit.tar.gz`
- manifest：`build/rvspoc-pre-submit/kleidicv-pre-submit.tar.gz.manifest.txt`
- SHA-256 以 manifest 中的 `archive_sha256` 为准，避免报告对自身归档形成哈希自引用。
- 归档策略已验证：不包含 `.git`、构建目录、SSH 配置、A210 私有日志或临时结果。

## 未完成事项

以下事项必须由提交负责人在最后一步确认，但本轮不代为执行：

- 审阅当前工作区 3 个核心改动和本目录新增文档/脚本。
- 确认官方仓库目标、提交分支、提交说明和队伍授权。
- 负责人明确授权后，才执行 commit/push 或其他官方提交动作。
