// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class HisparseOrderedResolve : public OpDef {
public:
    explicit HisparseOrderedResolve(const char* name) : OpDef(name) {
        // The two signatures differ only in the dtype of the current KV write slots.
        const std::initializer_list<ge::Format> ndFormat = {ge::FORMAT_ND, ge::FORMAT_ND};
        const std::initializer_list<ge::DataType> i32 = {ge::DT_INT32, ge::DT_INT32};
        Input("logical").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat).IgnoreContiguous();
        Input("starts").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Input("states").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Input("source").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat).IgnoreContiguous();
        Input("resident").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat).IgnoreContiguous();
        Input("hot").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat).IgnoreContiguous();
        Input("valid_rows").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Input("lengths").ParamType(OPTIONAL).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Input("write_slots").ParamType(OPTIONAL).DataType({ge::DT_INT32, ge::DT_INT64}).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Input("request_ids").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Attr("hostRows").AttrType(REQUIRED).Int();
        Attr("hotRows").AttrType(REQUIRED).Int();
        Attr("attentionBlockStride").AttrType(REQUIRED).Int();
        Attr("requests").AttrType(REQUIRED).Int();
        Attr("logicalStride").AttrType(REQUIRED).Int();
        Attr("sourceStride").AttrType(REQUIRED).Int();
        Attr("residentStride").AttrType(REQUIRED).Int();
        Attr("hotStride").AttrType(REQUIRED).Int();
        Attr("attentionStride").AttrType(REQUIRED).Int();
        Attr("teamSize").AttrType(REQUIRED).Int();
        Output("tags").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Output("shadow").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Output("lru").ParamType(REQUIRED).DataType({ge::DT_INT16, ge::DT_INT16}).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Output("physical").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Output("attention").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat).IgnoreContiguous();
        Output("swap_host").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Output("swap_device").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Output("swap_counts").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat);
        Output("stats").ParamType(REQUIRED).DataType({ge::DT_INT64, ge::DT_INT64}).Format(ndFormat).UnknownShapeFormat(ndFormat);

        // Caller-owned scratch. All AIVs exchange summaries through the
        // same device allocation on each replay of a captured decode.
        Output("exchange").ParamType(REQUIRED).DataType(i32).Format(ndFormat).UnknownShapeFormat(ndFormat);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicShapeSupportFlag(true)
            .DynamicRankSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("prebuildPattern.value", "Opaque");
        AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(HisparseOrderedResolve);
}  // namespace ops
