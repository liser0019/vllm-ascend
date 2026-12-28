# SPDX-License-Identifier: Apache-2.0
add_op_to_compiled_list()
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE
        hisparse_resolve_residency_def.cpp
    )
endif()
add_modules_sources(
    OPTYPE hisparse_resolve_residency
    ACLNNTYPE aclnn
)
set(HISPARSE_RESOLVE_RESIDENCY_OPTIONS -Wno-deprecated-declarations --cce-auto-sync=off)
if ("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    list(APPEND HISPARSE_RESOLVE_RESIDENCY_OPTIONS
        -mllvm -cce-vf-remove-membar=false
        -mllvm -cce-aicore-hoist-movemask=false
    )
endif()
add_ops_compile_options(
    OP_NAME HisparseResolveResidency
    OPTIONS ${HISPARSE_RESOLVE_RESIDENCY_OPTIONS}
)
