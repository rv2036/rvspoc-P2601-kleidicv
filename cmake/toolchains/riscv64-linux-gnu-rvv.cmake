# SPDX-FileCopyrightText: 2024 - 2025 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-FileCopyrightText: 2026 P2601 contributors
#
# SPDX-License-Identifier: Apache-2.0

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)

set(RISCV_TRIPLE "riscv64-linux-gnu" CACHE STRING
    "RISC-V cross-toolchain GNU target triple")
set(CMAKE_C_COMPILER "${RISCV_TRIPLE}-gcc")
set(CMAKE_CXX_COMPILER "${RISCV_TRIPLE}-g++")
set(CMAKE_AR "${RISCV_TRIPLE}-ar")
set(CMAKE_RANLIB "${RISCV_TRIPLE}-ranlib")

set(CMAKE_C_FLAGS_INIT "-march=rv64gcv -mabi=lp64d")
set(CMAKE_CXX_FLAGS_INIT "-march=rv64gcv -mabi=lp64d")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-march=rv64gcv -mabi=lp64d")
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
