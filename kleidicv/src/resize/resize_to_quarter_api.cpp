// SPDX-FileCopyrightText: 2026 Zhuozhao Xia
//
// SPDX-License-Identifier: Apache-2.0

#include "kleidicv/dispatch.h"
#include "kleidicv/resize/resize_linear.h"

KLEIDICV_MULTIVERSION_C_API_WITH_SME(
    kleidicv_resize_to_quarter_u8,
    &kleidicv::KLEIDICV_BASELINE_NAMESPACE::resize_to_quarter_u8,
    KLEIDICV_SVE2_IMPL_IF(&kleidicv::sve2::resize_to_quarter_u8),
    &kleidicv::sme::resize_to_quarter_u8,
    KLEIDICV_SME2_IMPL_IF(&kleidicv::sme2::resize_to_quarter_u8));
