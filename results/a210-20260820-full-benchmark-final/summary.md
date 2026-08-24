<!--
SPDX-FileCopyrightText: 2026 P2601 contributors

SPDX-License-Identifier: Apache-2.0
-->

# A210 全量 benchmark（最终有效口径）

状态：`PASS_FOR_PRE_SUBMISSION`。这是 A210 真机的提交前成对数据，不是官方评分或排名。

## 环境与口径

- 平台：A210、`riscv64`、GCC 14.2.0、CMake 3.31.6。
- 环境快照：Linux 6.6.0、8 CPU、约 7.6 GiB 内存；板卡未暴露 cpufreq 频率接口，因此不虚构固定频率。
- 输入：`320×180`；FHD `1280×720` 的纯 scalar 运行上限另见 [`../a210-20260820-fhd-scalar-limit/`](../a210-20260820-fhd-scalar-limit/)。
- RVV：`-march=rv64gcv -mabi=lp64d`，二进制反汇编含 1187 个 `vsetvli`。
- scalar：`-march=rv64gc -mabi=lp64d`、`-DKLEIDICV_ENABLE_RVV=OFF`，反汇编 `vsetvli=0`。
- Google Benchmark：v1.9.2；`--benchmark_min_time=0.2s`、`--benchmark_repetitions=3`。
- 三轮均为同一输入、同一二进制、同一 371 项集合；scalar/RVV 每轮退出码均为 0。

## 逐轮结果

| 轮次 | scalar 总时间 | RVV 总时间 | aggregate | median | 低于 0.98x 的慢点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 17.21 s | 0.81 s | 21.251x | 3.876x | 45 |
| 2 | 18.38 s | 0.81 s | 22.693x | 3.923x | 42 |
| 3 | 16.33 s | 0.81 s | 20.121x | 3.851x | 43 |

每轮 comparator 均报告 `common=371 missing_in_rvv=0`。YUV/BGR 转换、部分 Gaussian/median、光流和 `sum_f32` 等慢点原样保留，不能写成“所有算子都加速”。

## 统计补充

下表的 `p95_speedup` 和 `ratio_stddev` 针对 371 个用例的逐项 `scalar_mean / rvv_mean`；`effective_case_throughput` 是同一用例集合按累计 mean 时间计算的 case/s，不是图像像素吞吐率。

| 轮次 | p95 speedup | 加速比总体标准差 | scalar effective case/s | RVV effective case/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 162.089x | 837.915x | 21.556 | 458.094 |
| 2 | 186.492x | 955.087x | 20.183 | 458.024 |
| 3 | 179.270x | 822.833x | 22.723 | 457.208 |

命令行比较器会同时输出上述统计；原始日志、命令和哈希保持不变。

## 二进制与来源校验

- A210 源码归档（运行时）：`ec8d39353e67f7b616bc52f28802a55c8a7614a11aa28e952ab436a49aee4731`。
- Google Benchmark v1.9.2 源码包：`409075176168dc46bbb81b74c1b4b6900385b5d16bfc181d678afb060d928bd3`。
- RVV benchmark 二进制：`debfb448ada69ff19ce42cc425b6ac0dafa5258b3ef62b8bd6362b0d7fce6a2d`。
- scalar benchmark 二进制：`0175cd652ddf0ac8733da5fbe81b3babb01c67732d9b4b25bcc67971f2121afd`。
- scalar CMakeCache：`KLEIDICV_ENABLE_RVV=OFF`；scalar 反汇编 `vsetvli=0`。

## 原始证据

| 文件 | SHA-256 |
| --- | --- |
| [`benchmark-scalar-r1.log`](benchmark-scalar-r1.log) | `178f3ecf379f38c13e40c1d5f771110371628449027bca92bdd61ce97ab1fb51` |
| [`benchmark-rvv-r1.log`](benchmark-rvv-r1.log) | `0bef9fce3639c0977a076a43b8ea1deee412b2ad9c78bed3e337439a6381861e` |
| [`benchmark-scalar-r2.log`](benchmark-scalar-r2.log) | `d54891952495714c292fdd42e4194e4f1befb3c95c51ae5245660c722769c6ac` |
| [`benchmark-rvv-r2.log`](benchmark-rvv-r2.log) | `4d1e9bb8679d0318848de83b61ca201b03906044fd1f770b4feced4549a0074b` |
| [`benchmark-scalar-r3.log`](benchmark-scalar-r3.log) | `b1a7aa039c37702eba7a44c43cd919744a61441dd680b4964049123cd71fa3b3` |
| [`benchmark-rvv-r3.log`](benchmark-rvv-r3.log) | `223905dc370098b3bc33c860838bcb37f81a73c540e4d6a288424ae2dbd6eea3` |
| [`run.log`](run.log) | `a8b7f2a8c9e5ef989de6c76bc11ee706ebf183e9448f197305667609c10993dd` |

所有哈希均为下载后本地文件的 SHA-256；原始日志不应手工编辑。
