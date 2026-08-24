<!--
SPDX-FileCopyrightText: 2026 P2601 contributors

SPDX-License-Identifier: Apache-2.0
-->

# A210 benchmark 配置审计记录

状态：`INVALID_NOT_FOR_SCORING`。本记录解释一次被主动废弃的 benchmark 配置，不属于最终性能结果。

## 发现

第一次 scalar 构建仅设置了 `-march=rv64gc -mabi=lp64d`，但没有显式设置
`KLEIDICV_ENABLE_RVV=OFF`。由于 A210 的 `CMAKE_SYSTEM_PROCESSOR` 命中 RISC-V，
`kleidicv/CMakeLists.txt` 会把 `KLEIDICV_ENABLE_RVV` 默认设为 `ON`；因此该二进制的
反汇编仍包含 750 个 `vsetvli`，不能作为 scalar 基线。

## 处置

- 该批 scalar 日志不进入最终结果目录，也不用于性能结论。
- 修正后的配置显式使用 `-DKLEIDICV_ENABLE_RVV=OFF`，CMakeCache 为 `OFF`，反汇编
  `vsetvli=0`，二进制 SHA-256 为 `0175cd652ddf0ac8733da5fbe81b3babb01c67732d9b4b25bcc67971f2121afd`。
- FHD 正确 scalar partial 运行上限见 [`a210-20260820-fhd-scalar-limit/`](a210-20260820-fhd-scalar-limit/)。
- 最终主 benchmark 只接受修正后二进制与 `rv64gcv` RVV 二进制的成对结果，使用 320×180 完成三轮、371 项全量对照，见 [`a210-20260820-full-benchmark-final/`](a210-20260820-full-benchmark-final/)。

这条记录用于防止后续复现时把“ISA 编译参数”误当作“工程 RVV 开关已经关闭”。
