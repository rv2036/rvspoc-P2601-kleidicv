<!--
SPDX-FileCopyrightText: 2026 P2601 contributors

SPDX-License-Identifier: Apache-2.0
-->

# A210 复现与交接流程

本文只描述验证流程，不包含个人私钥、Token、固定密码或预约评论内容。

## 1. 预约和连接

按[官方预约使用指南](https://github.com/shiptux/rvspoc-board-queue/blob/main/README.md)完成选手登记、公钥登记和预约。确认 Bot 返回 `slot 已开始` 后再连接。

SSH 配置中的板卡主机名只能是 `board-01` 或 `board-02`；Bot 返回的 `board-01-<slot-id>` 是预约记录号，不是 `HostName`。

连接验收：

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=10 rvspoc-board "hostname; id -un; uname -m"
```

必须看到来自板卡的主机名、GitHub 用户名和 `riscv64`。跳板机和控制机只负责透传。

## 2. 板端准备

板端依赖不足时，只在用户明确授权的 A210 任期内安装：

```bash
sudo apt update
sudo apt install -y --no-install-recommends build-essential cmake
```

本项目验证脚本不会自动执行 `sudo`，也不会修改启动项、分区、内核或 K1 环境。

## 3. 传输源码

官方推荐使用 OpenSSH 的 legacy scp 模式：

```powershell
scp -O .\rvspoc-pre-submit.tar.gz rvspoc-board:/tmp/
ssh rvspoc-board "mkdir -p /tmp/kleidicv-pre-submit && tar -xzf /tmp/rvspoc-pre-submit.tar.gz -C /tmp/kleidicv-pre-submit"
```

传输后可核对：

```powershell
ssh rvspoc-board "sha256sum /tmp/rvspoc-pre-submit.tar.gz"
```

## 4. 构建和测试

在板端源码根目录执行：

```bash
bash scripts/rvspoc_a210_validate.sh \
  /tmp/kleidicv-pre-submit \
  /tmp/kleidicv-a210-build
```

脚本会：

1. 检查 `riscv64`。
2. 以 `rv64gcv/lp64d` 和 Release 配置 CMake。
3. 编译库、RVV smoke 和完整 API 测试目标。
4. 只运行 `kleidicv-rvv-*` smoke。
5. 运行 API 测试，并默认排除会申请超大内存的 `CornerCasesLargeLoad`/`BigSourceImage`。
6. 把主机、工具链、测试结果写入 build 目录下的报告文件。

不要直接运行 `check-kleidicv` 代替脚本；该目标可能包含板卡无法承受的超大内存测试。

## 5. 官方 benchmark

P2601 要求保存完整 `kleidicv-benchmark` 数据。分别以 `rv64gcv` 和 `rv64gc`、
`KLEIDICV_BENCHMARK=ON` 构建 RVV/scalar 二进制，并关闭 Google Benchmark 自身的
gtest 测试依赖：

```bash
cmake -S "$SOURCE" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS='-march=rv64gcv -mabi=lp64d' \
  -DKLEIDICV_ENABLE_RVV=ON -DKLEIDICV_BUILD_TESTS=OFF \
  -DKLEIDICV_BUILD_EXAMPLES=OFF -DKLEIDICV_BUILD_THREAD=OFF \
  -DKLEIDICV_BENCHMARK=ON -DBENCHMARK_ENABLE_TESTING=OFF \
  -DBENCHMARK_ENABLE_GTEST_TESTS=OFF
cmake --build "$BUILD" -j4
```

scalar 构建必须同时使用 `-march=rv64gc -mabi=lp64d` 和
`-DKLEIDICV_ENABLE_RVV=OFF`，并使用独立构建目录；只改 ISA 参数不足以关闭
RISC-V 默认启用的 RVV CMake 目标。benchmark 驱动会用反汇编再次检查 scalar
没有 `vsetvli`。然后运行：

```bash
bash scripts/rvspoc_a210_benchmark.sh \
  "$RVV_BUILD/benchmark/kleidicv-benchmark" \
  "$SCALAR_BUILD/benchmark/kleidicv-benchmark" \
  /tmp/kleidicv-a210-benchmark
```

脚本默认是 1280×720、三轮交错、每个 benchmark 重复三次；本轮可完整复核的主结果使用
`IMAGE_WIDTH=320 IMAGE_HEIGHT=180`，FHD scalar 运行上限见结果目录；4K 可设置
`IMAGE_WIDTH=3840 IMAGE_HEIGHT=2160`。结果目录必须连同 `run.log`、六个原始日志和
环境/源码 SHA-256 一起保存。三轮日志可分别分析，例如：

```powershell
python scripts/rvspoc_compare_a210_benchmark.py `
  results\benchmark-rvv-r1.log results\benchmark-scalar-r1.log
```

解析器保留带空格的 benchmark 名称；不要使用只接受 `[A-Za-z0-9_]` 的旧脚本作为完整分母。

## 6. OpenCV conformity

使用 `conformity/opencv/CMakeLists.txt` 构建 vanilla `subordinate` 和启用 KleidiCV RVV 的 `manager`，两者必须使用同一 OpenCV 4.13.0 源码包和同一 A210 工具链。A210 原生验证命令为：

```bash
cmake -S conformity/opencv -B "$BUILD/opencv_default" -G 'Unix Makefiles' \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS='-march=rv64gc -mabi=lp64d' \
  -DWITH_KLEIDICV=OFF -DOPENCV_URL="file:///tmp/opencv-4.13.0.tar.gz"
cmake --build "$BUILD/opencv_default" --target subordinate -j4

cmake -S conformity/opencv -B "$BUILD/opencv_kleidicv" -G 'Unix Makefiles' \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS='-march=rv64gcv -mabi=lp64d' \
  -DWITH_KLEIDICV=ON -DKLEIDICV_SOURCE_PATH="$SOURCE" \
  -DKLEIDICV_ENABLE_SME=OFF -DOPENCV_URL="file:///tmp/opencv-4.13.0.tar.gz"
cmake --build "$BUILD/opencv_kleidicv" --target manager -j4
"$BUILD/opencv_kleidicv/bin/manager" "$BUILD/opencv_default/bin/subordinate" \
  > "$BUILD/conformity.log" 2>&1
```

放行条件是退出码 0、日志中没有 `[FAIL]`；当前 A210 证据为 644/644。构建目录只用于复现，结果日志应下载回本地后再清理。

## 7. 保存结果

任期结束前必须把报告和必要产物传回本地：

```powershell
scp -O -r rvspoc-board:/tmp/kleidicv-a210-build/rvspoc-a210-validation.txt .\a210-validation.txt
```

官方说明任期结束会重置板卡，板端源码、安装包、构建结果和日志均不保证保留；不要把保存动作推迟到 slot 结束后。

## 8. 清理

只删除本次创建的精确临时路径：

```bash
rm -rf -- /tmp/kleidicv-pre-submit /tmp/kleidicv-a210-build
```

删除前确认路径位于 `/tmp` 且由本次任务创建。不要删除其他选手的 home 目录，不要运行 `reboot`。
