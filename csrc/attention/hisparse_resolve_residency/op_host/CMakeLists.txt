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
if ("ascend910b" IN_LIST ASCEND_COMPUTE_UNIT OR "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT)
    add_ops_compile_options(
        OP_NAME HisparseResolveResidency
        COMPUTE_UNIT ascend910b ascend910_93
        OPTIONS -Wno-deprecated-declarations --cce-auto-sync=off
    )
endif()
if ("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    add_ops_compile_options(
        OP_NAME HisparseResolveResidency
        COMPUTE_UNIT ascend950
        OPTIONS -Wno-deprecated-declarations --cce-auto-sync=off
                -mllvm -cce-vf-remove-membar=false
                -mllvm -cce-aicore-hoist-movemask=false
    )
endif()
