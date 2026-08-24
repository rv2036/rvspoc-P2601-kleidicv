<!--
SPDX-FileCopyrightText: 2026 P2601 contributors

SPDX-License-Identifier: Apache-2.0
-->

# A210 OpenCV 4.13 一致性验收摘要

状态：`PASS`。这是提交前 A210 实机证据，不代表已经提交或获得官方最终评分。

## 运行结果

- 平台：A210、`riscv64`、Linux 6.6.0。
- 工具链：GCC 14.2.0、CMake 3.31.6、Unix Makefiles。
- manager：当前 KleidiCV RVV，`-march=rv64gcv -mabi=lp64d`。
- subordinate：vanilla OpenCV 4.13.0，`-march=rv64gc -mabi=lp64d`。
- 对照用例：644 项；失败：0；manager 返回码：0。
- 日志 SHA-256：`708f05a65940668f98224526b68819ce44117acdeb471bbb27aef9adcc6d1f5d`。
- manager SHA-256：`ed99ea4d61593fc411c12c3b227dcd3d8ab124b5a6f26a17af295f20db1fd0f7`。
- subordinate SHA-256：`f9e4b49a151c68893b514301a655b3d1f5dcaaecd58d197e9e87f0cfb37d2a51`。

原始日志：[`conformity.log`](conformity.log)。

## 本轮修复的根因

1. FetchContent 包装工程中的 `patch` 未使用 `--binary`，CRLF 补丁在 A210 上被误判为上下文不匹配；已在 `conformity/opencv/CMakeLists.txt` 做最小修复。
2. OpenCV `rvv_hal` 在包装工程中使用外层 `CMAKE_SOURCE_DIR`，头文件路径指向错误目录；已在包装层给 `rvv_hal` 补充实际 `OpenCV_SOURCE_DIR` include 路径。
3. RVV float32→int8/uint8 对 NaN 的映射与 OpenCV 不同；独立 KleidiCV API 保持 NaN→0，OpenCV HAL 适配层按 OpenCV 规则映射到对应饱和上界。
4. RVV float32 scale 使用分离乘加，和 OpenCV 的融合乘加产生超出阈值的 1 ULP 差异；已使用 RVV FMA。

## 限制

- 这是 OpenCV 4.13.0 wrapper 的 644 项对照套件，不等同于官方评分结果。
- benchmark 中仍可能存在 YUV、merge、exp 等慢点；一致性通过不等于每个算子都加速。
- 远端临时构建目录和日志在下载后清理；本地保留日志和本摘要。
