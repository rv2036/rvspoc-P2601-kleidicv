# P2601 RVV 移植验证与复现说明

本文说明本分支的构建方式、正确性验证和性能复现方法。代码基于赛事指定 KleidiCV `26.03` 开发；性能结果采用本分支与同源标量构建的对照。

## 提交信息

- 分支：`zhuozhao/rvv-port`
- 验证提交：`7195b489edf17a0d21a4e63fcb1e1f2152ecea51`
- 作者：Zhuozhao Xia `<i@xiazhuozhao.com>`
- RVV 代码按 VLEN-agnostic 方式编写，不假定固定向量长度。

## 验证环境

- 真机：MUSE Pi Pro，RISC-V 64 位，RVV 1.0，VLEN=256
- 操作系统：Bianbu Star 2.1，Linux 6.6.63，glibc 2.39
- 编译器：GNU GCC 16.1，`riscv64-unknown-linux-gnu`
- 模拟器：QEMU 8.2.9 user mode
- OpenCV 交叉检查：OpenCV 4.13.0，GNU GCC 16.1，单线程

赛事验证平台为 A210；MUSE Pi Pro 仅为提交前真机验证环境，代码不限定该板卡。构建依赖 CMake 3.16 以上、C++17 工具链和 Google Benchmark 1.9.2；benchmark 依赖由项目的 CMake FetchContent 获取。运行时不需要 root 权限，也不需要修改系统配置。建议固定到同一个空闲 CPU 核，并在设备温度稳定后采样。

## 构建

RVV 构建：

```sh
cmake -S . -B build-riscv-rvv \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64-linux-gnu.cmake \
  -DRISCV_GNU_TOOLCHAIN_ROOT=/path/to/riscv-gnu \
  -DRISCV_ARCH=rv64gcv -DRISCV_ABI=lp64d \
  -DCMAKE_CXX_FLAGS='-fno-tree-vectorize' \
  -DKLEIDICV_ENABLE_RVV=ON \
  -DKLEIDICV_BUILD_TESTS=OFF \
  -DKLEIDICV_BUILD_BENCHMARKS=ON \
  -DKLEIDICV_BENCHMARK=ON
cmake --build build-riscv-rvv -j
```

对照构建使用同一编译器、源码和 Release 配置，只关闭 RVV，并通过 `-fno-tree-vectorize` 防止编译器把标量基线自动向量化：

```sh
cmake -S . -B build-riscv-scalar \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64-linux-gnu.cmake \
  -DRISCV_GNU_TOOLCHAIN_ROOT=/path/to/riscv-gnu \
  -DRISCV_ARCH=rv64gc -DRISCV_ABI=lp64d \
  -DCMAKE_CXX_FLAGS='-fno-tree-vectorize' \
  -DKLEIDICV_ENABLE_RVV=OFF \
  -DKLEIDICV_BUILD_TESTS=OFF \
  -DKLEIDICV_BUILD_BENCHMARKS=ON \
  -DKLEIDICV_BENCHMARK=ON
cmake --build build-riscv-scalar -j
```

RVV 对象库由项目自身附加 `-march=rv64gcv -mabi=lp64d`。专项冒烟测试可在单独构建目录中加入 `-DKLEIDICV_BUILD_RVV_SMOKE_TEST=ON`，然后构建 `kleidicv-rvv-smoke-test` 目标。验证原则是同一提交、同一编译器、仅切换 RVV 路径。

API 测试使用同样的编译器和 ISA 参数，在单独目录启用测试目标：

```sh
cmake -S . -B build-riscv-tests \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64-linux-gnu.cmake \
  -DRISCV_GNU_TOOLCHAIN_ROOT=/path/to/riscv-gnu \
  -DRISCV_ARCH=rv64gcv -DRISCV_ABI=lp64d \
  -DCMAKE_CXX_FLAGS='-fno-tree-vectorize' \
  -DKLEIDICV_ENABLE_RVV=ON \
  -DKLEIDICV_BUILD_TESTS=ON \
  -DKLEIDICV_BUILD_BENCHMARKS=OFF \
  -DKLEIDICV_BUILD_EXAMPLES=OFF
cmake --build build-riscv-tests --target kleidicv-test -j
```

## 安装与部署

本仓库当前没有定义 CMake `install` 目标，验证时不需要写入目标机系统目录。库使用者可将构建产物与公开头文件部署到普通用户目录：

```sh
mkdir -p stage/lib stage/include
cp build-riscv-rvv/kleidicv/libkleidicv.a stage/lib/
cp build-riscv-rvv/kleidicv_thread/libkleidicv_thread.a stage/lib/
cp -a kleidicv/include/kleidicv stage/include/
scp -r stage muse-pi-pro:/path/to/validation/
```

独立测试和 benchmark 不需要安装库，直接复制相应可执行文件即可。部署前后使用 `sha256sum` 核对文件，并用 `readelf -h`、`readelf -A` 确认 RISC-V 架构与 ISA 属性。

## 正确性验证

专项冒烟测试在 QEMU 上按三种 VLEN 运行：

```sh
for bits in 128 256 512; do
  qemu-riscv64 -cpu rv64,v=true,vlen=${bits},elen=64,vext_spec=v1.0 \
    -L /path/to/riscv/sysroot \
    build-riscv-rvv/test/rvv/kleidicv-rvv-smoke-test
done
```

三次均输出 `KleidiCV RVV smoke tests passed`。API 测试在 MUSE Pi Pro 上使用以下过滤器，避免两个上游超大内存压力用例：

```sh
./kleidicv-framework-test --gtest_color=no
./kleidicv-api-test \
  --gtest_filter='*:-*BigSourceImage:*CornerCasesLargeLoad' \
  --gtest_brief=1
```

从空构建目录生成的二进制在 MUSE Pi Pro 上执行 4496 项、通过 4479 项、上游标记跳过 17 项、失败 0 项；框架测试另有 36/36 项通过。未经筛选的 `BigSourceImage` 用例会尝试分配约 8.59 GB 内存，在验证板上因物理内存不足终止；这不是计算结果不一致。

## 性能结果

完整 benchmark 的复现命令如下；两套二进制必须来自前述两个构建目录：

```sh
taskset -c 7 ./kleidicv-benchmark-scalar \
  --benchmark_min_time=0.02s \
  --benchmark_out=scalar.json --benchmark_out_format=json
taskset -c 7 ./kleidicv-benchmark-rvv \
  --benchmark_min_time=0.02s \
  --benchmark_out=rvv.json --benchmark_out_format=json
```

2026-09-01 的完整单轮 sweep 中，标量与 RVV 各输出 371/371 项且名称集合完全一致；371 项加速比几何平均为 18.04x，中位数为 4.73x。按 1% 噪声区间统计，358 项提升、4 项持平、9 项低于标量。该完整 sweep 用于检查覆盖面；下面的重点表采用两轮中位数，降低单轮波动影响。

以下为 MUSE Pi Pro 单核、1280×720 数据、同一工具链下两轮 real-time 中位数。时间单位为毫秒，倍率为 `标量 / RVV`。

| 算子 | 标量 | RVV | 加速比 |
|---|---:|---:|---:|
| saturating_add_u8 | 9.816 | 1.521 | 6.45x |
| bitwise_and | 6.052 | 1.578 | 3.83x |
| compare_equal_u8 | 7.343 | 1.694 | 4.33x |
| threshold_binary_u8 | 7.196 | 0.819 | 8.78x |
| count_nonzeros_u8 | 5.676 | 0.738 | 7.69x |
| transpose_u8 | 7.636 | 5.644 | 1.35x |
| split_u8_4ch | 180.547 | 10.194 | 17.71x |
| merge_u8_4ch | 183.571 | 9.324 | 19.69x |
| f32_to_u8 | 51.256 | 2.332 | 21.98x |
| gray_to_rgb_u8 | 7.106 | 1.728 | 4.11x |
| rgb_to_bgr_u8 | 7.529 | 2.283 | 3.30x |
| resize_quarter_u8/ch1 | 8.034 | 0.365 | 22.03x |
| resize_linear_u8_r2/ch1 | 15.843 | 0.428 | 37.00x |
| gaussian_blur_u8 | 318.955 | 0.591 | 539.54x |
| sobel_vertical_u8 | 21.072 | 5.197 | 4.05x |
| sobel_horizontal_u8 | 21.271 | 6.823 | 3.12x |

16 项加速比的几何平均值为 **9.65x**。复现时对两个构建使用相同的 Google Benchmark 过滤器、迭代次数和 CPU 亲和性。

作为独立的功能级交叉检查，OpenCV 4.13.0 的 RVV HAL 在同一真机、同一编译器和单线程下测得：1280×720 8UC1 `bitwise_and` 中位数 1.00 ms，`transpose` 中位数 2.38 ms。由于 OpenCV perf 与本仓库 benchmark 的夹具和计时边界不同，这两个绝对值不用于计算相对加速比。

```sh
taskset -c 7 ./opencv_perf_core \
  --gtest_filter='Size_MatType_bitwise_and.bitwise_and/5:BinaryOpTest.transpose2d/10' \
  --perf_min_samples=10 --perf_force_samples=20 \
  --perf_time_limit=1 --perf_threads=1 --gtest_color=no
```

## RVV 覆盖审计口径

本分支在 `kleidicv/src` 下包含 20 个独立 RVV 实现翻译单元，覆盖 analysis、arithmetics、conversions、filters、morphology、resize 和 transform 七个目录；完整 benchmark 的标量/RVV 名称集合为 371/371。可用以下命令复核这两个分母：

```sh
find kleidicv/src -type f \
  \( -name '*rvv.cpp' -o -name '*_rvv.cpp' \) -print | sort
python3 - <<'PY'
import json
for path in ('scalar.json', 'rvv.json'):
    data = json.load(open(path, encoding='utf-8'))
    names = {row['name'] for row in data['benchmarks']
             if row.get('run_type') != 'aggregate'}
    print(path, len(names))
PY
```

“20 个翻译单元”和“371 个 benchmark 实例”分别是实现文件数与参数化性能用例数，不直接等同于题面所说的 Neon 算子函数数。赛事的 90% 指标应以 `26.03` 基线中实际注册的 Neon 公共算子清单为分母，再逐项确认同一 API 是否存在可执行 RVV 路径；不得用 benchmark 参数组合数量替代该覆盖率。

## 可移植性与结果解释

实现只依赖标准 RVV 1.0 intrinsic，使用 `vsetvl` 处理尾部，不使用 SpacemiT 专用汇编或固定 VLEN 假设。QEMU 三种 VLEN 与 VLEN=256 真机共同覆盖了向量长度可移植性。性能结果会随 CPU、频率、内存和温度变化；提交中的结论只比较同机、同编译器、同参数下的标量与 RVV 构建。

## AI 使用说明

开发过程中使用 AI 辅助热点定位、代码草拟、构建排障、测试编排和文档整理。按新增代码、测试和文档工作量估算，AI 辅助占比约 90%。实现、编译、真机运行、结果核对以及最终提交均由作者完成并复核。
