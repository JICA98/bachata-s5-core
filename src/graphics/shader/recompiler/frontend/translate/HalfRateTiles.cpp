#include "graphics/shader/recompiler/frontend/translate/HalfRateTiles.h"

#include "graphics/shader/halfRateTiles.h"
#include "graphics/shader/recompiler/frontend/translate/Translator.h"

#include <algorithm>
#include <cstdlib>
#include <array>
#include <string_view>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Frontend {

namespace {

namespace H = Libs::Graphics::HalfRateTiles;
using Decoder::Opcode;
using Decoder::OperandKind;

// LDS arrays of kSamples words each (graphics/shader/halfRateTiles.h).
enum Array : uint32_t {
	Valid   = 0,
	Depth   = 1,
	Gbuffer = 2, // 4 arrays
	Color   = 6, // 4 arrays
	Luma    = 10,
};
static_assert(Luma + 1 == H::kArrays);

// Joint bilateral weights, each 1 / (1 + t^2): spatial (sample distance in pixels), relative
// linear-depth difference (standard Z, far = 1, so 1 - depth is proportional to 1 / view depth)
// and normalized G-buffer difference. Steep enough that another surface's sample only matters
// when no same-surface sample is in reach.
constexpr float    kSpatialScale     = 0.7f;
constexpr float    kDepthSharpness   = 32.0f;
constexpr float    kGbufferSharpness = 16.0f;
constexpr uint32_t kTileSize         = H::kGuestGroupSize;
constexpr uint32_t kLastSample       = kTileSize - 2u;

const Decoder::Instruction* FindPc(const Decoder::Program& decoded, uint32_t pc) {
	const auto it = std::ranges::find_if(decoded.instructions,
	                                     [pc](const Decoder::Instruction& inst) { return inst.pc == pc; });
	return it == decoded.instructions.end() ? nullptr : &*it;
}

bool IsVgpr(const Decoder::Operand& operand, uint32_t reg) {
	return operand.kind == OperandKind::Vgpr && operand.reg == reg;
}

bool IsSgpr(const Decoder::Operand& operand, uint32_t reg) {
	return operand.kind == OperandKind::Sgpr && operand.reg == reg;
}

bool DescLoad(const Decoder::Instruction& inst, uint32_t dst, uint32_t offset) {
	return IsSgpr(inst.dst, dst) && inst.offset == offset && IsSgpr(inst.src0, 14);
}

struct Expect {
	uint32_t pc;
	Opcode   opcode;
	bool (*shape)(const Decoder::Instruction&);
};

bool Any(const Decoder::Instruction&) { return true; }

const std::array kExpected {
    Expect {H::kPcGroupId, Opcode::S_LSHL_B32, [](const Decoder::Instruction& i) { return IsSgpr(i.src0, 16); }},
    Expect {H::kPcFlatIndex, Opcode::V_LSHL_ADD_U32, [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 23); }},
    Expect {0x390, Opcode::V_CMPX_GT_U32, Any},
    Expect {0x3b4, Opcode::V_CMPX_LE_U32, Any},
    Expect {0x3bc, Opcode::V_MUL_LO_U32, Any},
    Expect {0x4a0, Opcode::S_MOV_B64, Any},
    Expect {0x4b4, Opcode::DS_ADD_RTN_U32, [](const Decoder::Instruction& i) { return i.offset == H::kListCounterByte; }},
    Expect {0x4cc, Opcode::DS_WRITE_B32, [](const Decoder::Instruction& i) { return i.offset == H::kListEntriesByte; }},
    Expect {H::kPcCullEnd, Opcode::S_MOV_B64, Any},
    Expect {H::kPcCoordX, Opcode::V_ADD_NC_U32, [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 24); }},
    Expect {H::kPcCoordY, Opcode::V_ADD_NC_U32, [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 25); }},
    Expect {H::kPcListBarrier, Opcode::S_BARRIER, Any},
    Expect {H::kPcBoundsCmp, Opcode::V_CMP_LE_U32, Any},
    Expect {H::kPcDepthDesc, Opcode::S_LOAD_DWORDX8, [](const Decoder::Instruction& i) { return DescLoad(i, 16, 128); }},
    Expect {H::kPcGbufferDesc, Opcode::S_LOAD_DWORDX8, [](const Decoder::Instruction& i) { return DescLoad(i, 24, 0); }},
    Expect {H::kPcDepthLoad, Opcode::IMAGE_LOAD,
            [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 26) && IsVgpr(i.src0, 24) && i.dmask == 0x1u; }},
    Expect {H::kPcGbufferLoad, Opcode::IMAGE_LOAD,
            [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 3) && IsVgpr(i.src0, 24) && i.dmask == 0xfu; }},
    Expect {H::kPcColorDesc, Opcode::S_LOAD_DWORDX8, [](const Decoder::Instruction& i) { return DescLoad(i, 0, 448); }},
    Expect {H::kPcColorStore, Opcode::IMAGE_STORE,
            [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 3) && IsVgpr(i.src0, 24) && i.dmask == 0xfu; }},
    Expect {H::kPcLumaDesc, Opcode::S_LOAD_DWORDX8, [](const Decoder::Instruction& i) { return DescLoad(i, 0, 480); }},
    Expect {H::kPcLumaStore, Opcode::IMAGE_STORE,
            [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 8) && IsVgpr(i.src0, 24) && i.dmask == 0x1u; }},
    Expect {H::kPcEnd, Opcode::S_ENDPGM, Any},
    Expect {H::kPcMaterialDesc, Opcode::S_LOAD_DWORDX8, [](const Decoder::Instruction& i) { return DescLoad(i, 0, 224); }},
    Expect {H::kPcMaterialLoad, Opcode::IMAGE_LOAD,
            [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 0) && IsVgpr(i.src0, 24) && i.dmask == 0x1u; }},
    Expect {H::kPcAlbedoDesc, Opcode::S_LOAD_DWORDX8, [](const Decoder::Instruction& i) { return DescLoad(i, 20, 32); }},
    Expect {H::kPcAlbedoLoad, Opcode::IMAGE_LOAD,
            [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 6) && IsVgpr(i.src0, 24) && i.dmask == 0xfu; }},
};

// Registers an instruction writes from its destination: loads write data_dwords, ALU ops one.
bool WritesVgpr(const Decoder::Instruction& inst, const Decoder::Operand& operand, uint32_t reg) {
	if (operand.kind != OperandKind::Vgpr) {
		return false;
	}
	const bool load = inst.family == Decoder::Family::DS || inst.family == Decoder::Family::MUBUF ||
	                  inst.family == Decoder::Family::MTBUF || inst.family == Decoder::Family::MIMG ||
	                  inst.family == Decoder::Family::FLAT;
	const uint32_t width = load ? std::max(inst.data_dwords, 1u) : 1u;
	return operand.reg <= reg && reg < operand.reg + width;
}

// The item code must be straight-line apart from EXECZ skips inside the range, must not write
// v23 (the item index the replay substitutes), and its only LDS writes are the list append.
bool CheckCullRange(const Decoder::Program& decoded, std::vector<Decoder::Instruction>& out, std::string* reason) {
	const auto fail = [&](const Decoder::Instruction& inst, const char* why) {
		if (reason != nullptr) {
			*reason = std::string(why) + " at pc 0x" + std::to_string(inst.pc) + ": " + Decoder::InstructionToString(inst);
		}
		return false;
	};
	for (const auto& inst: decoded.instructions) {
		if (inst.pc < H::kPcCullBegin || inst.pc >= H::kPcCullEnd) {
			continue;
		}
		const std::string text = Decoder::InstructionToString(inst);
		const std::string_view name(text);
		if (inst.opcode == Opcode::S_CBRANCH_EXECZ) {
			if (inst.branch_target <= inst.pc || inst.branch_target > H::kPcCullEnd) {
				return fail(inst, "EXECZ skip leaves the item code");
			}
			continue; // EXEC predication alone gives the same result
		}
		if (name.starts_with("S_BRANCH") || name.starts_with("S_CBRANCH") || name.starts_with("S_SETPC") ||
		    name.starts_with("S_SWAPPC") || name.starts_with("S_ENDPGM") || inst.opcode == Opcode::S_BARRIER) {
			return fail(inst, "control flow in the item code");
		}
		if (WritesVgpr(inst, inst.dst, 23) || WritesVgpr(inst, inst.dst2, 23)) {
			return fail(inst, "item code writes v23");
		}
		const bool lds_write = inst.family == Decoder::Family::DS && name.find("READ") == std::string_view::npos;
		if (lds_write && inst.pc != 0x4b4 && inst.pc != 0x4cc) {
			return fail(inst, "unexpected LDS write in the item code");
		}
		out.push_back(inst);
	}
	return true;
}

IR::MemoryInfo LdsWord() {
	IR::MemoryInfo memory;
	memory.kind            = IR::ResourceKind::Lds;
	memory.data_dwords     = 1;
	memory.data_bits       = 32;
	memory.component_count = 1;
	return memory;
}

} // namespace

std::optional<HalfRatePlan> MakeHalfRatePlan(uint64_t shader_hash, const Decoder::Program& decoded,
                                             uint8_t variant, uint32_t lds_dwords, uint8_t fill_mode,
                                             bool capture, std::string* reason) {
	if (const auto* ds = H::FindDsLighting(shader_hash); ds != nullptr) {
		const bool pass2 = (variant == H::kVariantAdaptive) && (fill_mode == H::kFillRetracePass);
		if (pass2) {
			// Pass 2 runs 100% native 8x8 shader; only verify pc 0 and s_endpgm exist.
			if (FindPc(decoded, 0u) == nullptr || FindPc(decoded, ds->pc_end) == nullptr) {
				if (reason != nullptr) *reason = "DS lighting pass2 missing entry/end";
				return std::nullopt;
			}
			HalfRatePlan plan;
			plan.half         = true;
			plan.ds_lighting  = ds;
			plan.retrace      = true;
			plan.retrace_pass = true;
			return plan;
		}
		const auto check_inst = [&](uint32_t pc, Opcode op, bool allow_x16 = false) -> const Decoder::Instruction* {
			const auto* inst = FindPc(decoded, pc);
			if (inst == nullptr) return nullptr;
			if (inst->opcode != op && !(allow_x16 && inst->opcode == Opcode::S_LOAD_DWORDX16)) return nullptr;
			return inst;
		};
		const auto* srt8_i   = check_inst(ds->pc_srt8_load, Opcode::S_LOAD_DWORDX2);
		const auto* wg_i     = check_inst(ds->pc_wg_hook, ds->family_b ? Opcode::V_ADD_NC_U32 : Opcode::V_LSHL_ADD_U32);
		const auto* tile_i   = check_inst(ds->pc_tile_load, Opcode::BUFFER_LOAD_FORMAT_X);
		const auto* cx_i     = check_inst(ds->pc_coord_x, Opcode::V_LSHL_ADD_U32);
		const auto* cy_i     = check_inst(ds->pc_coord_y, Opcode::V_LSHL_ADD_U32);
		const auto* srt0_i   = check_inst(ds->pc_srt0_load, Opcode::S_LOAD_DWORDX2);
		const auto* mdesc_i  = check_inst(ds->pc_mat_desc, Opcode::S_LOAD_DWORDX8);
		const auto* mload_i  = check_inst(ds->pc_mat_load, Opcode::IMAGE_LOAD);
		const auto* ddesc_i  = check_inst(ds->pc_depth_desc, Opcode::S_LOAD_DWORDX8);
		const auto* dload_i  = check_inst(ds->pc_depth_load, Opcode::IMAGE_LOAD);
		const auto* gdesc_i  = check_inst(ds->pc_gbuf_desc, Opcode::S_LOAD_DWORDX8, true);
		const auto* g1_i     = check_inst(ds->pc_gbuf1_load, Opcode::IMAGE_LOAD);
		const auto* g0_i     = check_inst(ds->pc_gbuf0_load, Opcode::IMAGE_LOAD);
		const auto* cdesc_i  = check_inst(ds->pc_color_desc, Opcode::S_LOAD_DWORDX8);
		const auto* cload_i  = check_inst(ds->pc_color_load, Opcode::IMAGE_LOAD);
		const auto* cstore_i = check_inst(ds->pc_color_store, Opcode::IMAGE_STORE);
		const auto* end_i    = check_inst(ds->pc_end, Opcode::S_ENDPGM);
		const Decoder::Instruction* ldesc_i  = ds->family_b ? check_inst(ds->pc_luma_desc, Opcode::S_LOAD_DWORDX8) : nullptr;
		const Decoder::Instruction* lstore_i = ds->family_b ? check_inst(ds->pc_luma_store, Opcode::IMAGE_STORE) : nullptr;
		if (!srt8_i || !wg_i || !tile_i || !cx_i || !cy_i || !srt0_i || !mdesc_i || !mload_i ||
		    !ddesc_i || !dload_i || !gdesc_i || !g1_i || !g0_i || !cdesc_i || !cload_i || !cstore_i || !end_i ||
		    (ds->family_b && (!ldesc_i || !lstore_i))) {
			if (reason != nullptr) *reason = "DS lighting opcode/pc mismatch";
			return std::nullopt;
		}
		const uint32_t patch_dwords = H::kLdsDwords + H::kAdaptiveLdsDwords;
		if (lds_dwords < patch_dwords) {
			if (reason != nullptr) *reason = "DS lighting LDS size too small";
			return std::nullopt;
		}
		HalfRatePlan plan;
		plan.half                = true;
		plan.ds_lighting         = ds;
		plan.retrace             = true;
		plan.retrace_pass        = false;
		plan.adaptive_base_bytes = (lds_dwords - H::kAdaptiveLdsDwords) * 4u;
		plan.lds_base_bytes      = (lds_dwords - patch_dwords) * 4u;
		plan.srt0_load           = *srt0_i;
		plan.srt8_load           = *srt8_i;
		plan.material_desc       = *mdesc_i;
		plan.material_load       = *mload_i;
		plan.depth_desc          = *ddesc_i;
		plan.depth_load          = *dload_i;
		plan.gbuffer_desc        = *gdesc_i;
		plan.gbuffer_load        = *g1_i;
		plan.gbuffer_load0       = *g0_i;
		plan.color_desc          = *cdesc_i;
		plan.color_load          = *cload_i;
		plan.color_store         = *cstore_i;
		if (ds->family_b) {
			plan.luma_desc  = *ldesc_i;
			plan.luma_store = *lstore_i;
		}
		return plan;
	}
	if (shader_hash == H::kDsSunShadowHash) {
		const std::array kDsSunExpected {
		    Expect {H::kDsSunPcCoordX, Opcode::V_LSHL_ADD_U32,
		            [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 16) && IsSgpr(i.src0, 2); }},
		    Expect {H::kDsSunPcCoordY, Opcode::V_LSHL_ADD_U32,
		            [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 17) && IsSgpr(i.src0, 3); }},
		    Expect {H::kDsSunPcDepthDesc, Opcode::S_LOAD_DWORDX8,
		            [](const Decoder::Instruction& i) { return IsSgpr(i.dst, 4) && IsSgpr(i.src0, 20) && i.offset == 0x980u; }},
		    Expect {H::kDsSunPcDepthLoad, Opcode::IMAGE_LOAD,
		            [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 2) && IsVgpr(i.src0, 16) && i.dmask == 0x1u; }},
		    Expect {H::kDsSunPcColorDesc, Opcode::S_LOAD_DWORDX8,
		            [](const Decoder::Instruction& i) { return IsSgpr(i.dst, 0) && IsSgpr(i.src0, 22) && i.offset == 0x30u; }},
		    Expect {H::kDsSunPcColorStore, Opcode::IMAGE_STORE,
		            [](const Decoder::Instruction& i) { return IsVgpr(i.dst, 0) && IsVgpr(i.src0, 16) && i.dmask == 0x3u; }},
		    Expect {H::kDsSunPcEnd, Opcode::S_ENDPGM, Any},
		};
		for (const auto& expect: kDsSunExpected) {
			const auto* inst = FindPc(decoded, expect.pc);
			if (inst == nullptr || inst->opcode != expect.opcode || !expect.shape(*inst)) {
				if (reason != nullptr) {
					*reason = "DS sun shadow mismatch at pc 0x" + std::to_string(expect.pc);
				}
				return std::nullopt;
			}
		}
		if (lds_dwords < H::kLdsDwords) {
			if (reason != nullptr) *reason = "DS sun shadow LDS size too small";
			return std::nullopt;
		}
		HalfRatePlan plan;
		plan.half           = true;
		plan.ds_sun_shadow  = true;
		plan.lds_base_bytes = (lds_dwords - H::kLdsDwords) * 4u;
		plan.depth_desc     = *FindPc(decoded, H::kDsSunPcDepthDesc);
		plan.depth_load     = *FindPc(decoded, H::kDsSunPcDepthLoad);
		plan.color_desc     = *FindPc(decoded, H::kDsSunPcColorDesc);
		plan.color_store    = *FindPc(decoded, H::kDsSunPcColorStore);
		return plan;
	}
	for (const auto& expect: kExpected) {
		const auto* inst = FindPc(decoded, expect.pc);
		if (inst == nullptr || inst->opcode != expect.opcode || !expect.shape(*inst)) {
			if (reason != nullptr) {
				*reason = "unexpected instruction at pc 0x" + std::to_string(expect.pc);
			}
			return std::nullopt;
		}
	}
	HalfRatePlan plan;
	plan.half           = variant == H::kVariantHalf;
	plan.capture        = capture;
	plan.capture_region = plan.half ? H::kCheckRegionHalf : H::kCheckRegionNative;
	plan.fill_mode      = fill_mode;
	const bool variant3 = variant == H::kVariantAdaptive;
	plan.adaptive     = variant3 && H::LoopDiagnostic();
	plan.retrace      = variant3 && !plan.adaptive;
	plan.retrace_pass = plan.retrace && fill_mode == H::kFillRetracePass;
	if (plan.retrace_pass) plan.fill_mode = 0;
	plan.half     = plan.half || variant3;
	plan.capture  = plan.capture && !variant3; // the check's stress split would share the loop's pre block
	plan.capture_region = plan.half ? H::kCheckRegionHalf : H::kCheckRegionNative;
	const uint32_t check_dwords    = H::CheckEnabled() && !variant3 ? H::kCheckLdsDwords : 0u;
	const uint32_t adaptive_dwords = variant3 ? H::kAdaptiveLdsDwords : 0u;
	const uint32_t patch_dwords    = (plan.half ? H::kLdsDwords : 0u) + adaptive_dwords + check_dwords;
	if (lds_dwords < patch_dwords) {
		if (reason != nullptr) {
			*reason = "LDS size does not include the patch";
		}
		return std::nullopt;
	}
	if (!CheckCullRange(decoded, plan.cull, reason)) {
		return std::nullopt;
	}
	plan.check_base_bytes    = (lds_dwords - check_dwords) * 4u;
	plan.adaptive_base_bytes = (lds_dwords - check_dwords - adaptive_dwords) * 4u;
	plan.lds_base_bytes      = (lds_dwords - patch_dwords) * 4u;
	if (plan.half) {
		plan.splits[plan.split_count++].pc = H::kPcCullBegin;
		if (plan.capture) {
			plan.splits[plan.split_count++].pc = H::kPcListBarrier;
		}
	}
	if (!plan.half) {
		return plan;
	}
	plan.depth_desc     = *FindPc(decoded, H::kPcDepthDesc);
	plan.gbuffer_desc   = *FindPc(decoded, H::kPcGbufferDesc);
	plan.depth_load     = *FindPc(decoded, H::kPcDepthLoad);
	plan.gbuffer_load   = *FindPc(decoded, H::kPcGbufferLoad);
	plan.color_desc     = *FindPc(decoded, H::kPcColorDesc);
	plan.color_store    = *FindPc(decoded, H::kPcColorStore);
	plan.luma_desc      = *FindPc(decoded, H::kPcLumaDesc);
	plan.luma_store     = *FindPc(decoded, H::kPcLumaStore);
	plan.material_desc  = *FindPc(decoded, H::kPcMaterialDesc);
	plan.material_load  = *FindPc(decoded, H::kPcMaterialLoad);
	plan.albedo_desc    = *FindPc(decoded, H::kPcAlbedoDesc);
	plan.albedo_load    = *FindPc(decoded, H::kPcAlbedoLoad);
	return plan;
}

IR::U32 Translator::HalfRateConst(uint32_t value) {
	return IR::U32(IR::Value(value));
}

IR::F32 Translator::HalfRateFloat(float value) {
	return IR::F32(IR::Value::F32(value));
}

IR::F32 Translator::HalfRateFloatOp(IR::ValueOpcode opcode, IR::F32 lhs, IR::F32 rhs) {
	return IR::F32(ir.Emit(opcode, {lhs, rhs}));
}

IR::U32 Translator::HalfRateLocal(uint32_t axis) {
	return IR::U32(ir.Emit(IR::ValueOpcode::GetBuiltin,
	                       {IR::Value(static_cast<uint32_t>(IR::StageInputKind::LocalInvocationId)), IR::Value(axis)}));
}

// Thread index in the 8x8 group (= sample index of its even/even pixel).
IR::U32 Translator::HalfRateFlatIndex() {
	return ir.IAdd(ir.ShiftLeftLogical(HalfRateLocal(1), HalfRateConst(3)), HalfRateLocal(0));
}

IR::U32 Translator::HalfRateLdsAddress(uint32_t array, IR::U32 index) {
	return ir.IAdd(HalfRateConst(half_rate->lds_base_bytes + array * H::kSamples * 4u),
	               ir.ShiftLeftLogical(index, HalfRateConst(2)));
}

void Translator::HalfRateStash(uint32_t array, IR::U32 index, IR::U32 value) {
	WriteSharedU32(1, HalfRateLdsAddress(array, index), {value, IR::Value(0u), IR::Value(0u), IR::Value(0u)},
	               LdsWord(), current_pc);
}

IR::U32 Translator::HalfRateLoad(uint32_t array, IR::U32 index) {
	return IR::U32(LoadSharedU32(1, HalfRateLdsAddress(array, index), LdsWord(), current_pc));
}

void Translator::HalfRateBefore(const Decoder::Instruction& inst) {
	if (half_rate == nullptr) {
		return;
	}
	if (half_rate->ds_lighting != nullptr) {
		const auto* ds = half_rate->ds_lighting;
		if (half_rate->retrace_pass) {
			if (inst.pc == 0u) DsLightingPass2Group();
			return;
		}
		if (inst.pc == 0u) {
			DsLightingEntry();
		} else if (inst.pc == ds->pc_color_store) {
			using O = IR::ValueOpcode;
			const auto idx = DsLightingSampleIndex();
			const auto dr = HalfRateFloatOp(O::FPSub32, ir.BitCastF32(ir.GetVectorReg(static_cast<IR::VectorReg>(0))),
			                                ir.BitCastF32(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegDsOldR))));
			const auto dg = HalfRateFloatOp(O::FPSub32, ir.BitCastF32(ir.GetVectorReg(static_cast<IR::VectorReg>(1))),
			                                ir.BitCastF32(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegDsOldG))));
			const auto db = HalfRateFloatOp(O::FPSub32, ir.BitCastF32(ir.GetVectorReg(static_cast<IR::VectorReg>(2))),
			                                ir.BitCastF32(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegDsOldB))));
			HalfRateStash(Color + 0u, idx, ir.BitCastU32(dr));
			HalfRateStash(Color + 1u, idx, ir.BitCastU32(dg));
			HalfRateStash(Color + 2u, idx, ir.BitCastU32(db));
			HalfRateStash(Valid, idx, HalfRateConst(1));
			m_ds_saved_exec = ir.GetExec();
			ir.SetExec(IR::U1(IR::Value(false))); // defer store until edge check
		} else if (ds->family_b && inst.pc == ds->pc_luma_store) {
			HalfRateStash(Luma, DsLightingSampleIndex(), ir.GetVectorReg(static_cast<IR::VectorReg>(ds->luma_reg)));
			m_ds_saved_exec = ir.GetExec();
			ir.SetExec(IR::U1(IR::Value(false)));
		} else if (inst.pc == ds->pc_end) {
			DsLightingReconstruct();
		}
		return;
	}
	if (half_rate->ds_sun_shadow) {
		if (inst.pc == H::kDsSunPcEnd) {
			DsSunShadowReconstruct();
		}
		return;
	}
	if (half_rate->adaptive && H::CheckEnabled() && inst.pc == 0x1d7cu) {
		ir.SetVectorReg(static_cast<IR::VectorReg>(kRegLightIterations), HalfRateConst(0)); // light loop entry
	}
		if (inst.pc == 0u && half_rate->half) {
		ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegTileLive), HalfRateConst(0));
	}
	if (!half_rate->half) {
		return;
	}
	switch (inst.pc) {
		case H::kPcCullBegin: HalfRateCull(); break;
		case H::kPcBoundsCmp:
			// s12/s13 now hold the screen extent the kernel checks its pixels against.
			ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegExtentX), ir.GetScalarReg(static_cast<IR::ScalarReg>(12)));
			ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegExtentY), ir.GetScalarReg(static_cast<IR::ScalarReg>(13)));
			break;
		case H::kPcEnd:
			if (half_rate->retrace_pass) {
				break; // pass 2 stored its pixels through the guest's own stores
			}
			if (half_rate->adaptive) {
				HalfRateLoopExit();
			} else {
				HalfRateReconstruct();
				if (half_rate->retrace) HalfRateExportList();
			}
			break;
		case H::kPcGroupId:
			if (half_rate->retrace_pass) HalfRateRetraceGroup();
			break;
		case H::kPcColorStore:
			// Diagnostic: KYTY_RT_HALF_RETRACE_RED=1 makes pass 2 store pure red.
			if (half_rate->retrace_pass && std::getenv("KYTY_RT_HALF_RETRACE_RED") != nullptr) {
				ir.SetVectorReg(static_cast<IR::VectorReg>(3), HalfRateConst(0x40800000u)); // 4.0f
				ir.SetVectorReg(static_cast<IR::VectorReg>(4), HalfRateConst(0));
				ir.SetVectorReg(static_cast<IR::VectorReg>(5), HalfRateConst(0));
				ir.SetVectorReg(static_cast<IR::VectorReg>(6), HalfRateConst(0x3f800000u));
			}
			break;
		default: break;
	}
}

void Translator::HalfRateAfter(const Decoder::Instruction& inst) {
	if (half_rate == nullptr) {
		return;
	}
	if (half_rate->ds_lighting != nullptr) {
		if (half_rate->retrace_pass) return;
		const auto* ds = half_rate->ds_lighting;
		if (inst.pc == ds->pc_wg_hook) {
			DsLightingWgHook();
		} else if (ds->family_b && inst.pc == ds->pc_tile_load) {
			DsLightingTileLoad();
		} else if (inst.pc == ds->pc_coord_x) {
			DsLightingCoordX();
		} else if (inst.pc == ds->pc_coord_y) {
			DsLightingCoordY();
		} else if (inst.pc == ds->pc_depth_load) {
			HalfRateStash(Depth, DsLightingSampleIndex(), ir.GetVectorReg(static_cast<IR::VectorReg>(ds->depth_reg)));
		} else if (inst.pc == ds->pc_gbuf1_load) {
			HalfRateStash(Gbuffer + 1u, DsLightingSampleIndex(), ir.GetVectorReg(static_cast<IR::VectorReg>(ds->gbuf1_reg)));
		} else if (inst.pc == ds->pc_gbuf0_load) {
			HalfRateStash(Gbuffer + 0u, DsLightingSampleIndex(), ir.GetVectorReg(static_cast<IR::VectorReg>(ds->gbuf0_reg)));
		} else if (inst.pc == ds->pc_color_load) {
			ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegDsOldR), ir.GetVectorReg(static_cast<IR::VectorReg>(0)));
			ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegDsOldG), ir.GetVectorReg(static_cast<IR::VectorReg>(1)));
			ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegDsOldB), ir.GetVectorReg(static_cast<IR::VectorReg>(2)));
		} else if (inst.pc == ds->pc_color_store || (ds->family_b && inst.pc == ds->pc_luma_store)) {
			ir.SetExec(m_ds_saved_exec);
		}
		return;
	}
	if (half_rate->ds_sun_shadow) {
		switch (inst.pc) {
			case H::kDsSunPcCoordY: DsSunShadowRemap(); break;
			case H::kDsSunPcDepthLoad:
				HalfRateStash(Depth, HalfRateFlatIndex(), ir.GetVectorReg(static_cast<IR::VectorReg>(2)));
				break;
			case H::kDsSunPcColorStore:
				HalfRateStash(Color + 0u, HalfRateFlatIndex(), ir.GetVectorReg(static_cast<IR::VectorReg>(0)));
				HalfRateStash(Color + 1u, HalfRateFlatIndex(), ir.GetVectorReg(static_cast<IR::VectorReg>(1)));
				break;
			default: break;
		}
		return;
	}
	if (half_rate->adaptive && H::CheckEnabled() && (inst.pc == 0x1de4u || inst.pc == 0x1df0u)) {
		HalfRateLightLoopDump(inst.pc);
	}
		if (inst.pc == H::kPcListBarrier && half_rate->adaptive) {
		HalfRateLoopEnter();
	}
	if (inst.pc == H::kPcListBarrier && half_rate->capture) {
		HalfRateCapture();
	}
	if (!half_rate->half) {
		return;
	}
	switch (inst.pc) {
		case H::kPcFlatIndex:
			// The item index of the guest's first culling pass; the replay adds 64k.
			ir.SetVectorReg(static_cast<IR::VectorReg>(23), HalfRateFlatIndex());
			break;
		case H::kPcCoordY:
			if (half_rate->retrace_pass) {
				HalfRateRetraceRemap();
			} else {
				HalfRateRemap();
			}
			break;
		default: break;
	}
	if (half_rate->retrace_pass) {
		return; // pass 2 keeps no samples
	}
	switch (inst.pc) {
		case H::kPcDepthLoad:
			HalfRateStash(Depth, HalfRateFlatIndex(), ir.GetVectorReg(static_cast<IR::VectorReg>(26)));
			break;
		case H::kPcGbufferLoad:
			for (uint32_t k = 0; k < 4u; k++) {
				HalfRateStash(Gbuffer + k, HalfRateFlatIndex(), ir.GetVectorReg(static_cast<IR::VectorReg>(3u + k)));
			}
			break;
		case H::kPcColorStore:
			for (uint32_t k = 0; k < 4u; k++) {
				HalfRateStash(Color + k, HalfRateFlatIndex(), ir.GetVectorReg(static_cast<IR::VectorReg>(3u + k)));
			}
			HalfRateStash(Valid, HalfRateFlatIndex(), HalfRateConst(1));
			break;
		case H::kPcLumaStore:
			HalfRateStash(Luma, HalfRateFlatIndex(), ir.GetVectorReg(static_cast<IR::VectorReg>(8)));
			break;
		case H::kPcMaterialLoad:
			if (half_rate->capture) HalfRateCheckStash(H::kCheckLdsMaterial, ir.GetVectorReg(static_cast<IR::VectorReg>(0)));
			break;
		case H::kPcAlbedoLoad:
			if (half_rate->capture) {
				for (uint32_t k = 0; k < 4u; k++) {
					HalfRateCheckStash(H::kCheckLdsAlbedo + k * H::kSamples, ir.GetVectorReg(static_cast<IR::VectorReg>(6u + k)));
				}
			}
			break;
		default: break;
	}
}

// Light culling for 256 items with 64 threads: the guest's item code, pass k with
// v23 = thread + 64k, each from the EXEC the guest has there. Passes 1..3 sit in their own blocks
// behind a uniform branch on 64k < item count (s51, loaded by pass 0's replay of pc 0x384): items
// at or past the count fail the guest's own first test, so a skipped pass is one that would append
// nothing. The original code then runs with EXEC off and v3 = 0, so it skips to the end of the
// culling without appending.
void Translator::HalfRateCull() {
	const auto exec   = ir.GetExec();
	const auto thread = HalfRateFlatIndex();
	const auto pass   = [&](uint32_t k) {
		ir.SetExec(exec);
		ir.SetVectorReg(static_cast<IR::VectorReg>(23), ir.IAdd(thread, HalfRateConst(k * H::kThreads)));
		for (const auto& inst: half_rate->cull) {
			TranslateInstruction(inst);
		}
	};
	pass(0);
	for (uint32_t k = 1; k < H::kCullPasses; k++) {
		auto*      from  = ir.CurrentBlock();
		const auto count = ir.GetScalarReg(static_cast<IR::ScalarReg>(51));
		const auto taken = ir.ULessThan(HalfRateConst(k * H::kThreads), count);
		from->condition  = taken;
		ir.Emit(IR::ValueOpcode::Reference, {taken});
		ir.SetBlock(half_rate->splits[0].pass[k - 1u]);
		pass(k);
		ir.SetBlock(half_rate->splits[0].tail[k - 1u]);
	}
	ir.SetVectorReg(static_cast<IR::VectorReg>(23), thread);
	ir.SetVectorReg(static_cast<IR::VectorReg>(3), HalfRateConst(0));
	ir.SetExec(IR::U1(IR::Value(false)));
}

// After the prologue: each thread takes the even/even pixel of its 2x2 and clears its sample's
// valid flag.
void Translator::HalfRateRemap() {
	const auto origin_x = ir.GetScalarReg(static_cast<IR::ScalarReg>(12));
	const auto origin_y = ir.GetScalarReg(static_cast<IR::ScalarReg>(13));
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginX), origin_x);
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginY), origin_y);
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegTileLive), HalfRateConst(1));
	// kFillQuarter (timing probe): contiguous pixels of the top-left quarter instead of every other one.
	const uint32_t stride_shift = half_rate->fill_mode == H::kFillQuarter && !half_rate->adaptive && !half_rate->retrace ? 0u : 1u;
	ir.SetVectorReg(static_cast<IR::VectorReg>(24), ir.IAdd(origin_x, ir.ShiftLeftLogical(HalfRateLocal(0), HalfRateConst(stride_shift))));
	ir.SetVectorReg(static_cast<IR::VectorReg>(25), ir.IAdd(origin_y, ir.ShiftLeftLogical(HalfRateLocal(1), HalfRateConst(stride_shift))));
	HalfRateStash(Valid, HalfRateFlatIndex(), HalfRateConst(0));
	if (half_rate->retrace) {
		// Pass 1: clear the LDS edge list (ordered before the fill by its barrier).
		const auto exec = ir.GetExec();
		ir.SetExec(ir.LogicalAnd(ir.IEqual(HalfRateLocal(0), HalfRateConst(0)), ir.IEqual(HalfRateLocal(1), HalfRateConst(0))));
		WriteSharedU32(1, HalfRateConst(half_rate->adaptive_base_bytes), {HalfRateConst(0), IR::Value(0u), IR::Value(0u), IR::Value(0u)},
		               LdsWord(), current_pc);
		WriteSharedU32(1, HalfRateConst(half_rate->adaptive_base_bytes + 4u), {HalfRateConst(0), IR::Value(0u), IR::Value(0u), IR::Value(0u)},
		               LdsWord(), current_pc);
		ir.SetExec(exec);
	}
	if (half_rate->capture) {
		HalfRateCheckStash(H::kCheckLdsMaterial, HalfRateConst(0));
		for (uint32_t k = 0; k < 4u; k++) HalfRateCheckStash(H::kCheckLdsAlbedo + k * H::kSamples, HalfRateConst(0));
	}
}

// Check mode: one word per sample (thread) in the check scratch, array base `word` (in words).
void Translator::HalfRateCheckStash(uint32_t word, IR::U32 value) {
	const auto address = ir.IAdd(HalfRateConst(half_rate->check_base_bytes + word * 4u),
	                             ir.ShiftLeftLogical(HalfRateFlatIndex(), HalfRateConst(2)));
	WriteSharedU32(1, address, {value, IR::Value(0u), IR::Value(0u), IR::Value(0u)}, LdsWord(), current_pc);
}

IR::U32 Translator::HalfRateCheckLoad(uint32_t word, IR::U32 index) {
	const auto address = ir.IAdd(HalfRateConst(half_rate->check_base_bytes + word * 4u),
	                             ir.ShiftLeftLogical(index, HalfRateConst(2)));
	return IR::U32(LoadSharedU32(1, address, LdsWord(), current_pc));
}

// KYTY_RT_HALF_CHECK, after the list barrier (graphics/shader/halfRateTiles.h "Check log").
// 1) Synthetic stress culling: the guest's item code over the tile's designed item count, each
// record replaced by a zero position and a +-1e30 radius, appending through the guest's own atomic
// into an LDS scratch list (no 16-entry cap) and ORing a mask. Native: 256 threads x 1 item;
// half: 64 threads x 4 passes, passes 1..3 behind the same uniform branches as the real culling.
// 2) Thread 0 logs the real list, the item count and the stress results. Registers the item code
// writes are restored; the real list in LDS is not touched.
void Translator::HalfRateCapture() {
	using O = IR::ValueOpcode;
	const auto exec = ir.GetExec();
	std::array<IR::U32, 24> saved_v {};
	for (uint32_t r = 0; r < saved_v.size(); r++) saved_v[r] = ir.GetVectorReg(static_cast<IR::VectorReg>(3u + r));
	std::vector<std::pair<uint32_t, IR::U32>> saved_s;
	for (uint32_t r = 16; r <= 35; r++) saved_s.emplace_back(r, ir.GetScalarReg(static_cast<IR::ScalarReg>(r)));
	for (uint32_t r = 48; r <= 51; r++) saved_s.emplace_back(r, ir.GetScalarReg(static_cast<IR::ScalarReg>(r)));
	const auto saved_vcc_lo = ir.GetVccLo();
	const auto saved_vcc_hi = ir.GetVccHi();
	const auto saved_scc    = ir.GetScc();
	const auto item_count   = ir.GetScalarReg(static_cast<IR::ScalarReg>(51));

	const auto lx     = HalfRateLocal(0);
	const auto ly     = HalfRateLocal(1);
	const auto lead   = ir.LogicalAnd(ir.IEqual(lx, HalfRateConst(0)), ir.IEqual(ly, HalfRateConst(0)));
	const auto tile_x = ir.ShiftRightLogical(ir.GetScalarReg(static_cast<IR::ScalarReg>(12)), HalfRateConst(4));
	const auto tile_y = ir.ShiftRightLogical(ir.GetScalarReg(static_cast<IR::ScalarReg>(13)), HalfRateConst(4));
	const auto tile   = ir.IAdd(ir.IMul(tile_y, HalfRateConst(H::kCheckTilesX)), tile_x);
	// Designed count: kStressCounts[tile % 13], as a select chain on tile - 13 * (tile / 13).
	const auto tile_mod = ir.ISub(tile, ir.IMul(IR::U32(ir.Emit(O::ConvertU32F32, {IR::F32(ir.Emit(O::FPMul32,
	                          {IR::F32(ir.Emit(O::ConvertF32U32, {tile})), HalfRateFloat(1.0f / 13.0f)}))})),
	                          HalfRateConst(13)));
	auto designed = HalfRateConst(H::kStressCounts[0]);
	for (uint32_t i = 1; i < H::kStressCounts.size(); i++) {
		designed = ir.Select(ir.IEqual(tile_mod, HalfRateConst(i)), HalfRateConst(H::kStressCounts[i]), designed);
	}
	const auto check_word = [&](uint32_t word) { return HalfRateConst(half_rate->check_base_bytes + word * 4u); };
	ir.SetExec(lead);
	for (uint32_t w = 0; w < 1u + H::kCheckMaskDwords + H::kRejectCounters; w++) {
		const uint32_t word = w == 0 ? H::kCheckLdsCounter
		                    : w <= H::kCheckMaskDwords ? H::kCheckLdsMask + (w - 1u)
		                                               : H::kCheckLdsRejected + (w - 1u - H::kCheckMaskDwords);
		WriteSharedU32(1, check_word(word), {HalfRateConst(0), IR::Value(0u), IR::Value(0u), IR::Value(0u)}, LdsWord(),
		               current_pc);
	}
	ir.Emit(O::Barrier);

	IR::U32    start {};
	const auto one_e30     = HalfRateConst(0x7149f2cau); // +1e30f
	const auto minus_e30   = HalfRateConst(0xf149f2cau); // -1e30f
	const uint32_t per_axis = half_rate->half ? H::kGroupSize : H::kGuestGroupSize;
	const auto     thread   = ir.IAdd(ir.IMul(ly, HalfRateConst(per_axis)), lx);
	const auto     pass     = [&](uint32_t k) {
		const auto item = ir.IAdd(thread, HalfRateConst(k * per_axis * per_axis));
		ir.SetExec(exec);
		ir.SetVectorReg(static_cast<IR::VectorReg>(23), item);
		for (const auto& original: half_rate->cull) {
			auto inst = original;
			if (inst.pc == 0x4b4u) inst.offset = half_rate->check_base_bytes + H::kCheckLdsCounter * 4u;
			if (inst.pc == 0x4ccu) inst.offset = half_rate->check_base_bytes + H::kCheckLdsList * 4u;
			if (inst.pc == 0x4c0u) {
				inst.src0       = Decoder::Operand {};
				inst.src0.kind  = OperandKind::LiteralConstant;
				inst.src0.value = H::kForcedItems;
			}
			TranslateInstruction(inst);
			if (inst.pc == 0x384u) ir.SetScalarReg(static_cast<IR::ScalarReg>(51), designed);
			if (inst.pc == 0x3a8u && k == 0u) start = ir.GetVccLo();
			if (inst.pc == 0x408u) {
				// Zero position, radius +-1e30 by StressPasses(item, tile).
				const auto hash = ir.BitwiseAnd(ir.ShiftRightLogical(ir.BitwiseXor(ir.IMul(item, HalfRateConst(0x9e37u)),
				                                                                   ir.IMul(tile, HalfRateConst(0x85ebu))),
				                                                     HalfRateConst(7)),
				                                HalfRateConst(7));
				// Only in EXEC lanes, like the load it replaces: lanes below the always-append start
				// are off here and keep v3 = 1 (their append flag).
				const auto live = ir.GetExec();
				const auto set  = [&](uint32_t r, IR::U32 value) {
					const auto reg = static_cast<IR::VectorReg>(r);
					ir.SetVectorReg(reg, ir.Select(live, value, ir.GetVectorReg(reg)));
				};
				for (uint32_t r = 3; r <= 5; r++) set(r, HalfRateConst(0));
				set(6, ir.Select(ir.INotEqual(hash, HalfRateConst(0)), one_e30, minus_e30));
			}
			if (inst.pc == 0x4a4u) {
				// EXEC holds the items the guest appends.
				const auto bit = ir.ShiftLeftLogical(HalfRateConst(1), ir.BitwiseAnd(item, HalfRateConst(31)));
				const auto at  = ir.IAdd(check_word(H::kCheckLdsMask), ir.ShiftLeftLogical(ir.ShiftRightLogical(item, HalfRateConst(5)), HalfRateConst(2)));
				ir.Emit(O::SharedAtomicOr32, {at, bit, ir.GetExec()}, AddMemoryInfo(LdsWord(), current_pc));
			}
		}
	};
	pass(0);
	if (half_rate->half) {
		const auto& split = half_rate->splits[1];
		for (uint32_t k = 1; k < H::kCullPasses; k++) {
			auto*      from  = ir.CurrentBlock();
			const auto taken = ir.ULessThan(HalfRateConst(k * H::kThreads), designed);
			from->condition  = taken;
			ir.Emit(O::Reference, {taken});
			ir.SetBlock(split.pass[k - 1u]);
			pass(k);
			ir.SetBlock(split.tail[k - 1u]);
		}
	}
	ir.Emit(O::Barrier);

	const auto inside = ir.LogicalAnd(ir.ULessThan(tile_x, HalfRateConst(H::kCheckTilesX)),
	                                  ir.ULessThan(tile_y, HalfRateConst(H::kCheckTilesY)));
	const auto write  = ir.LogicalAnd(lead, inside);
	ir.SetExec(write);
	const auto base = ir.IAdd(HalfRateConst(half_rate->capture_region * H::kCheckRegionDwords),
	                          ir.IMul(tile, HalfRateConst(H::kCheckEntryDwords)));
	const auto read = [&](IR::U32 byte) { return IR::U32(LoadSharedU32(1, byte, LdsWord(), current_pc)); };
	const auto log  = [&](uint32_t word, IR::U32 value) {
		ir.Emit(O::DebugLogStoreU32, {ir.IAdd(base, HalfRateConst(word)), value, write});
	};
	log(0, ir.IAdd(read(HalfRateConst(H::kListCounterByte)), HalfRateConst(1)));
	for (uint32_t i = 0; i < H::kListEntries; i++) {
		log(1 + i, read(HalfRateConst(H::kListEntriesByte + i * 4u)));
	}
	log(H::kCheckWordItems, item_count);
	log(H::kCheckWordDesigned, designed);
	log(H::kCheckWordStart, start);
	log(H::kCheckWordStressN, read(check_word(H::kCheckLdsCounter)));
	for (uint32_t i = 0; i < H::kForcedItems; i++) {
		log(H::kCheckWordStress + i, read(check_word(H::kCheckLdsList + i)));
	}
	for (uint32_t w = 0; w < H::kCheckMaskDwords; w++) {
		log(H::kCheckWordMask + w, read(check_word(H::kCheckLdsMask + w)));
	}

	for (uint32_t r = 0; r < saved_v.size(); r++) ir.SetVectorReg(static_cast<IR::VectorReg>(3u + r), saved_v[r]);
	for (const auto& [r, value]: saved_s) ir.SetScalarReg(static_cast<IR::ScalarReg>(r), value);
	ir.SetVccLo(saved_vcc_lo);
	ir.SetVccHi(saved_vcc_hi);
	ir.SetScc(saved_scc);
	ir.SetExec(exec);
}

// One pixel of the 2x2 that is not shaded, at (2x + dx, 2y + dy) for thread (x, y). Candidates
// are samples at (2x + ox, 2y + oy): kFillNearest4 the 1, 2 or 4 nearest (ox, oy in {0, 2 dx/dy}),
// kFillRing9 the 3x3 grid ox, oy in {-2, 0, 2}. Weights: distance, depth and G-buffer similarity.
void Translator::HalfRateFill(uint32_t dx_pixel, uint32_t dy_pixel, IR::U1 live) {
	using O = IR::ValueOpcode;
	const auto bx = ir.ShiftLeftLogical(HalfRateLocal(0), HalfRateConst(1));
	const auto by = ir.ShiftLeftLogical(HalfRateLocal(1), HalfRateConst(1));
	const auto tx = ir.IAdd(bx, HalfRateConst(dx_pixel));
	const auto ty = ir.IAdd(by, HalfRateConst(dy_pixel));
	const auto px = ir.IAdd(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginX)), tx);
	const auto py = ir.IAdd(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginY)), ty);
	const auto inside =
	    ir.LogicalAnd(ir.ULessThan(px, ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegExtentX))),
	                  ir.ULessThan(py, ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegExtentY))));
	ir.SetExec(ir.LogicalAnd(live, inside));
	ir.SetVectorReg(static_cast<IR::VectorReg>(24), px);
	ir.SetVectorReg(static_cast<IR::VectorReg>(25), py);
	TranslateInstruction(half_rate->depth_desc);
	TranslateInstruction(half_rate->depth_load);
	TranslateInstruction(half_rate->gbuffer_desc);
	TranslateInstruction(half_rate->gbuffer_load);

	const auto f   = [&](IR::U32 bits) { return ir.BitCastF32(bits); };
	const auto add = [&](IR::F32 a, IR::F32 b) { return HalfRateFloatOp(O::FPAdd32, a, b); };
	const auto sub = [&](IR::F32 a, IR::F32 b) { return HalfRateFloatOp(O::FPSub32, a, b); };
	const auto mul = [&](IR::F32 a, IR::F32 b) { return HalfRateFloatOp(O::FPMul32, a, b); };
	const auto rcp = [&](IR::F32 a) { return IR::F32(ir.Emit(O::FPRecip32, {a})); };
	const auto abs = [&](IR::F32 a) { return IR::F32(ir.Emit(O::FPAbs32, {a})); };
	const auto one = HalfRateFloat(1.0f);
	const auto falloff = [&](IR::F32 t) { return rcp(add(one, mul(t, t))); };

	const auto own_linear = sub(one, f(ir.GetVectorReg(static_cast<IR::VectorReg>(26))));
	const auto own_scale  = rcp(HalfRateFloatOp(O::FPMax32, abs(own_linear), HalfRateFloat(1e-7f)));
	std::array<IR::F32, 4> own_g {};
	auto                   own_g_energy = HalfRateFloat(0.0f);
	for (uint32_t k = 0; k < 4u; k++) {
		own_g[k]     = f(ir.GetVectorReg(static_cast<IR::VectorReg>(3u + k)));
		own_g_energy = add(own_g_energy, mul(own_g[k], own_g[k]));
	}
	// Check mode: the pixel's own material flags and albedo for the adaptive-rate estimate.
	IR::U32                own_material {};
	std::array<IR::F32, 4> own_albedo {};
	auto                   own_albedo_energy = HalfRateFloat(0.0f);
	if (half_rate->capture) {
		TranslateInstruction(half_rate->material_desc);
		TranslateInstruction(half_rate->material_load);
		own_material = ir.GetVectorReg(static_cast<IR::VectorReg>(0));
		TranslateInstruction(half_rate->albedo_desc);
		TranslateInstruction(half_rate->albedo_load);
		for (uint32_t k = 0; k < 4u; k++) {
			own_albedo[k]     = f(ir.GetVectorReg(static_cast<IR::VectorReg>(6u + k)));
			own_albedo_energy = add(own_albedo_energy, mul(own_albedo[k], own_albedo[k]));
		}
	}
	auto luma_min        = HalfRateFloat(3.0e38f);
	auto luma_max        = HalfRateFloat(0.0f);
	auto any_same_mat    = IR::U1(IR::Value(false));
	auto any_other_mat   = IR::U1(IR::Value(false));
	auto best_albedo     = HalfRateFloat(0.0f);

	const auto ftx = IR::F32(ir.Emit(O::ConvertF32U32, {tx}));
	const auto fty = IR::F32(ir.Emit(O::ConvertF32U32, {ty}));

	std::array<IR::F32, 4> color {};
	color.fill(HalfRateFloat(0.0f));
	auto luma   = HalfRateFloat(0.0f);
	auto weight = HalfRateFloat(0.0f);
	auto best   = HalfRateFloat(0.0f); // best same-surface similarity of a valid candidate
	std::vector<uint32_t> xs;
	std::vector<uint32_t> ys;
	if (half_rate->fill_mode == H::kFillRing9) {
		xs = {0xfffffffeu, 0u, 2u};
		ys = {0xfffffffeu, 0u, 2u};
	} else {
		xs = dx_pixel != 0u ? std::vector<uint32_t> {0u, 2u} : std::vector<uint32_t> {0u};
		ys = dy_pixel != 0u ? std::vector<uint32_t> {0u, 2u} : std::vector<uint32_t> {0u};
	}
	for (const uint32_t oy: ys) {
		for (const uint32_t ox: xs) {
			const auto cx      = ir.IAdd(bx, HalfRateConst(ox));
			const auto cy      = ir.IAdd(by, HalfRateConst(oy));
			const auto in_tile = ir.LogicalAnd(ir.ULessThan(cx, HalfRateConst(kLastSample + 1u)),
			                                   ir.ULessThan(cy, HalfRateConst(kLastSample + 1u)));
			const auto safe_x  = IR::U32(ir.Emit(O::UMin32, {cx, HalfRateConst(kLastSample)}));
			const auto safe_y  = IR::U32(ir.Emit(O::UMin32, {cy, HalfRateConst(kLastSample)}));
			const auto index   = ir.IAdd(ir.ShiftRightLogical(safe_x, HalfRateConst(1)),
			                             ir.ShiftLeftLogical(ir.ShiftRightLogical(safe_y, HalfRateConst(1)), HalfRateConst(3)));
			const auto valid   = ir.LogicalAnd(in_tile, ir.IEqual(HalfRateLoad(Valid, index), HalfRateConst(1)));
			const auto dx      = sub(ftx, IR::F32(ir.Emit(O::ConvertF32U32, {safe_x})));
			const auto dy      = sub(fty, IR::F32(ir.Emit(O::ConvertF32U32, {safe_y})));
			const auto spatial = rcp(add(one, mul(add(mul(dx, dx), mul(dy, dy)), HalfRateFloat(kSpatialScale))));
			const auto linear  = sub(one, f(HalfRateLoad(Depth, index)));
			const auto depth_w = falloff(mul(mul(abs(sub(linear, own_linear)), own_scale), HalfRateFloat(kDepthSharpness)));
			auto       g_diff   = HalfRateFloat(0.0f);
			auto       g_energy = own_g_energy;
			for (uint32_t k = 0; k < 4u; k++) {
				const auto g = f(HalfRateLoad(Gbuffer + k, index));
				const auto d = sub(g, own_g[k]);
				g_diff       = add(g_diff, mul(d, d));
				g_energy     = add(g_energy, mul(g, g));
			}
			const auto g_w = falloff(mul(mul(g_diff, rcp(add(g_energy, HalfRateFloat(1e-4f)))), HalfRateFloat(kGbufferSharpness)));
			const auto w   = IR::F32(ir.Emit(O::SelectF32, {valid, mul(mul(spatial, depth_w), g_w), HalfRateFloat(0.0f)}));
			best = HalfRateFloatOp(O::FPMax32, best,
			                       IR::F32(ir.Emit(O::SelectF32, {valid, mul(depth_w, g_w), HalfRateFloat(0.0f)})));
			if (half_rate->capture || half_rate->adaptive || half_rate->retrace) {
				std::array<IR::F32, 3> rgb {};
				for (uint32_t k = 0; k < 3u; k++) rgb[k] = f(HalfRateLoad(Color + k, index));
				const auto lum = add(add(mul(rgb[0], HalfRateFloat(0.2126f)), mul(rgb[1], HalfRateFloat(0.7152f))),
				                     mul(rgb[2], HalfRateFloat(0.0722f)));
				luma_min = IR::F32(ir.Emit(O::SelectF32, {valid, HalfRateFloatOp(O::FPMin32, luma_min, lum), luma_min}));
				luma_max = IR::F32(ir.Emit(O::SelectF32, {valid, HalfRateFloatOp(O::FPMax32, luma_max, lum), luma_max}));
			}
			if (half_rate->capture) {
				const auto mat  = HalfRateCheckLoad(H::kCheckLdsMaterial, index);
				const auto same = ir.IEqual(mat, own_material);
				any_same_mat    = ir.LogicalOr(any_same_mat, ir.LogicalAnd(valid, same));
				any_other_mat   = ir.LogicalOr(any_other_mat, ir.LogicalAnd(valid, ir.LogicalNot(same)));
				auto a_diff   = HalfRateFloat(0.0f);
				auto a_energy = own_albedo_energy;
				for (uint32_t k = 0; k < 4u; k++) {
					const auto a = f(HalfRateCheckLoad(H::kCheckLdsAlbedo + k * H::kSamples, index));
					const auto d = sub(a, own_albedo[k]);
					a_diff       = add(a_diff, mul(d, d));
					a_energy     = add(a_energy, mul(a, a));
				}
				const auto a_w = falloff(mul(mul(a_diff, rcp(add(a_energy, HalfRateFloat(1e-4f)))), HalfRateFloat(kGbufferSharpness)));
				best_albedo    = IR::F32(ir.Emit(O::SelectF32, {valid, HalfRateFloatOp(O::FPMax32, best_albedo, a_w), best_albedo}));
			}
			for (uint32_t k = 0; k < 4u; k++) {
				color[k] = IR::F32(ir.Emit(O::FPFma32, {w, f(HalfRateLoad(Color + k, index)), color[k]}));
			}
			luma   = IR::F32(ir.Emit(O::FPFma32, {w, f(HalfRateLoad(Luma, index)), luma}));
			weight = add(weight, w);
		}
	}
	// Lit-luminance spread among the valid candidates (an edge the samples straddle).
	const auto spread        = mul(sub(luma_max, luma_min), rcp(HalfRateFloatOp(O::FPMax32, luma_max, HalfRateFloat(1e-3f))));
	const auto has_candidate = IR::U1(ir.Emit(O::FPOrdGreaterThanEqual32, {luma_max, luma_min}));
	if (half_rate->capture) {
		// KYTY_RT_HALF_CHECK: count unshaded pixels without a same-surface candidate.
		const auto count = [&](uint32_t counter, IR::U1 flag) {
			ir.Emit(O::SharedAtomicIAdd32,
			        {HalfRateConst(half_rate->check_base_bytes + (H::kCheckLdsRejected + counter) * 4u), HalfRateConst(1),
			         ir.LogicalAnd(ir.GetExec(), flag)},
			        AddMemoryInfo(LdsWord(), current_pc));
		};
		for (uint32_t t = 0; t < H::kRejectThresholds.size(); t++) {
			count(t, IR::U1(ir.Emit(O::FPOrdLessThan32, {best, HalfRateFloat(H::kRejectThresholds[t])})));
		}

		for (uint32_t t = 0; t < H::kSpreadThresholds.size(); t++) {
			count(3u + t, ir.LogicalAnd(has_candidate,
			                            IR::U1(ir.Emit(O::FPOrdGreaterThan32, {spread, HalfRateFloat(H::kSpreadThresholds[t])}))));
		}
		count(6, ir.LogicalAnd(has_candidate, ir.LogicalNot(any_same_mat)));
		count(7, any_other_mat);
		count(8, ir.LogicalAnd(has_candidate, IR::U1(ir.Emit(O::FPOrdLessThan32, {best_albedo, HalfRateFloat(0.5f)}))));
	}
	const auto any   = IR::U1(ir.Emit(O::FPOrdGreaterThan32, {weight, HalfRateFloat(0.0f)}));
	const auto scale = IR::F32(ir.Emit(O::SelectF32, {any, rcp(HalfRateFloatOp(O::FPMax32, weight, HalfRateFloat(1e-37f))), HalfRateFloat(0.0f)}));
	for (uint32_t k = 0; k < 4u; k++) {
		ir.SetVectorReg(static_cast<IR::VectorReg>(3u + k), ir.BitCastU32(mul(color[k], scale)));
	}
	ir.SetVectorReg(static_cast<IR::VectorReg>(8), ir.BitCastU32(mul(luma, scale)));
	if (half_rate->adaptive || half_rate->retrace) {
		// rt_half=2: an edge pixel is listed for the re-trace pass instead of being filled.
		// Diagnostic: rt_half=2 with rt_fill=9 keeps the loop but lists no pixel (one trip).
		const float threshold = half_rate->fill_mode == H::kFillRing9 ? 3.0e38f : H::kEdgeSpread;
		const auto edge = ir.LogicalAnd(ir.GetExec(), ir.LogicalAnd(has_candidate,
		                      IR::U1(ir.Emit(O::FPOrdGreaterThan32, {spread, HalfRateFloat(threshold)}))));
		const auto slot = IR::U32(ir.Emit(O::SharedAtomicIAdd32, {HalfRateConst(half_rate->adaptive_base_bytes), HalfRateConst(1), edge},
		                                  AddMemoryInfo(LdsWord(), current_pc)));
		const auto listed = ir.LogicalAnd(edge, ir.ULessThan(slot, HalfRateConst(H::kAdaptiveListMax)));
		// The 8x8 quadrant of the tile holding the pixel (word 1): pass 2 re-shades whole quadrants.
		const auto quadrant = ir.IAdd(ir.ShiftRightLogical(tx, HalfRateConst(3)),
		                              ir.ShiftLeftLogical(ir.ShiftRightLogical(ty, HalfRateConst(3)), HalfRateConst(1)));
		ir.Emit(O::SharedAtomicOr32, {HalfRateConst(half_rate->adaptive_base_bytes + 4u),
		                              ir.ShiftLeftLogical(HalfRateConst(1), quadrant), edge},
		        AddMemoryInfo(LdsWord(), current_pc));
		const auto exec   = ir.GetExec();
		ir.SetExec(listed);
		WriteSharedU32(1, ir.IAdd(HalfRateConst(half_rate->adaptive_base_bytes + 16u), ir.ShiftLeftLogical(slot, HalfRateConst(2))),
		               {ir.BitwiseOr(tx, ir.ShiftLeftLogical(ty, HalfRateConst(4))), IR::Value(0u), IR::Value(0u), IR::Value(0u)},
		               LdsWord(), current_pc);
		if (half_rate->retrace && (std::getenv("KYTY_RT_HALF_RETRACE_SAMPLES") != nullptr ||
		                           std::getenv("KYTY_RT_HALF_RETRACE_ODD") != nullptr)) {
			ir.SetExec(exec); // diagnostic: pass 1 fills listed pixels too (pass 2 re-shades samples)
		} else if (half_rate->retrace && std::getenv("KYTY_RT_HALF_RETRACE_RED") != nullptr) {
			// Diagnostic: listed pixels are stored green by pass 1 (pass 2 overwrites them red).
			for (uint32_t k = 0; k < 4u; k++) {
				const auto reg = static_cast<IR::VectorReg>(3u + k);
				ir.SetVectorReg(reg, ir.Select(listed, HalfRateConst(k == 1 ? 0x40800000u : k == 3 ? 0x3f800000u : 0u),
				                               ir.GetVectorReg(reg)));
			}
			ir.SetExec(exec);
		} else {
			ir.SetExec(ir.LogicalAnd(exec, ir.LogicalNot(listed)));
		}
	}
	TranslateInstruction(half_rate->color_desc);
	TranslateInstruction(half_rate->color_store);
	TranslateInstruction(half_rate->luma_desc);
	TranslateInstruction(half_rate->luma_store);
}

// Before s_endpgm: all samples of the tile are in LDS after the barrier; each thread fills the
// right, lower and diagonal pixel of its 2x2.
void Translator::HalfRateReconstruct() {
	if (!half_rate->adaptive && !half_rate->retrace &&
	    (half_rate->fill_mode == H::kFillOff || half_rate->fill_mode == H::kFillQuarter)) {
		return;
	}
	ir.Emit(IR::ValueOpcode::Barrier);
	const auto live = ir.IEqual(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegTileLive)), HalfRateConst(1));
	HalfRateFill(1, 0, live);
	HalfRateFill(0, 1, live);
	HalfRateFill(1, 1, live);
	if (half_rate->capture) {
		// Thread 0 logs the tile's rejected-pixel counts (the tile origin is in kRegOrigin*).
		using O = IR::ValueOpcode;
		ir.Emit(O::Barrier);
		const auto tile_x = ir.ShiftRightLogical(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginX)), HalfRateConst(4));
		const auto tile_y = ir.ShiftRightLogical(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginY)), HalfRateConst(4));
		const auto lead   = ir.LogicalAnd(ir.IEqual(HalfRateLocal(0), HalfRateConst(0)), ir.IEqual(HalfRateLocal(1), HalfRateConst(0)));
		const auto write  = ir.LogicalAnd(ir.LogicalAnd(lead, live),
		                                  ir.LogicalAnd(ir.ULessThan(tile_x, HalfRateConst(H::kCheckTilesX)),
		                                                ir.ULessThan(tile_y, HalfRateConst(H::kCheckTilesY))));
		ir.SetExec(write);
		const auto base = ir.IAdd(HalfRateConst(half_rate->capture_region * H::kCheckRegionDwords),
		                          ir.IMul(ir.IAdd(ir.IMul(tile_y, HalfRateConst(H::kCheckTilesX)), tile_x),
		                                  HalfRateConst(H::kCheckEntryDwords)));
		for (uint32_t t = 0; t < H::kRejectCounters; t++) {
			const auto value = IR::U32(LoadSharedU32(1, HalfRateConst(half_rate->check_base_bytes + (H::kCheckLdsRejected + t) * 4u),
			                                         LdsWord(), current_pc));
			ir.Emit(O::DebugLogStoreU32, {ir.IAdd(base, HalfRateConst(H::kCheckWordRejected + t)), value, write});
		}
	}
}

IR::U32 Translator::HalfRateWorkgroupId() {
	return IR::U32(ir.Emit(IR::ValueOpcode::GetBuiltin,
	                       {IR::Value(static_cast<uint32_t>(IR::StageInputKind::WorkgroupId)), IR::Value(0u)}));
}

// The re-trace buffer word where workgroup `group`'s edge list starts.
IR::U32 Translator::HalfRateRetraceList(IR::U32 group) {
	const auto safe = IR::U32(ir.Emit(IR::ValueOpcode::UMin32, {group, HalfRateConst(H::kRetraceGroups - 1u)}));
	return ir.IAdd(HalfRateConst(H::kRetraceListsWord), ir.IMul(safe, HalfRateConst(H::kRetraceListDwords)));
}

// rt_half=2 pass 1, after the fill: the workgroup's edge list goes to the re-trace buffer, and each
// 64-pixel chunk of it is appended to the compact list that pass 2 dispatches over.
void Translator::HalfRateExportList() {
	using O = IR::ValueOpcode;
	ir.Emit(O::Barrier); // the LDS edge list is complete
	const auto group = HalfRateWorkgroupId();
	const auto base  = HalfRateRetraceList(group);
	const auto count = IR::U32(LoadSharedU32(1, HalfRateConst(half_rate->adaptive_base_bytes), LdsWord(), current_pc));
	const auto fits  = ir.ULessThan(group, HalfRateConst(H::kRetraceGroups));
	const auto live  = ir.IEqual(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegTileLive)), HalfRateConst(1));
	const auto thread = HalfRateFlatIndex();
	const auto exec   = ir.GetExec();
	for (uint32_t r = 0; r < H::kAdaptiveListMax / H::kThreads; r++) {
		const auto index = ir.IAdd(thread, HalfRateConst(r * H::kThreads));
		const auto take  = ir.LogicalAnd(ir.LogicalAnd(fits, live), ir.ULessThan(index, count));
		ir.SetExec(take);
		const auto packed = IR::U32(LoadSharedU32(1, ir.IAdd(HalfRateConst(half_rate->adaptive_base_bytes + 16u),
		                                                    ir.ShiftLeftLogical(index, HalfRateConst(2))),
		                                          LdsWord(), current_pc));
		ir.Emit(O::RetraceStoreU32, {ir.IAdd(ir.IAdd(base, HalfRateConst(4)), index), packed, take});
	}
	const auto lead = ir.LogicalAnd(ir.LogicalAnd(fits, live), ir.LogicalAnd(ir.IEqual(HalfRateLocal(0), HalfRateConst(0)),
	                                                                       ir.IEqual(HalfRateLocal(1), HalfRateConst(0))));
	ir.SetExec(lead);
	ir.Emit(O::RetraceStoreU32, {base, count, lead});
	// One pass-2 group per 8x8 quadrant holding a listed pixel (group << 4 | quadrant).
	const auto quadrants = IR::U32(LoadSharedU32(1, HalfRateConst(half_rate->adaptive_base_bytes + 4u), LdsWord(), current_pc));
	for (uint32_t q = 0; q < 4u; q++) {
		const auto any = ir.LogicalAnd(lead, ir.INotEqual(ir.BitwiseAnd(quadrants, HalfRateConst(1u << q)), HalfRateConst(0)));
		ir.Emit(O::RetraceAppendU32, {ir.BitwiseOr(ir.ShiftLeftLogical(group, HalfRateConst(4)), HalfRateConst(q)), any});
	}
	ir.SetExec(exec);
}

// rt_half=2 pass 2, before the guest reads its workgroup id (pc 0x018): take the guest workgroup of
// this dispatch's compact-list entry, so the tile's prologue and culling run as for that tile.
void Translator::HalfRateRetraceGroup() {
	const auto entry = IR::U32(ir.Emit(IR::ValueOpcode::RetraceLoadU32,
	                                   {ir.IAdd(HalfRateConst(4), IR::U32(ir.Emit(IR::ValueOpcode::UMin32,
	                                                                             {HalfRateWorkgroupId(), HalfRateConst(H::kRetraceEntries - 1u)})))}));
	const auto group = ir.ShiftRightLogical(entry, HalfRateConst(4));
	ir.SetScalarReg(static_cast<IR::ScalarReg>(16), group);
	ir.SetScalarMaskTag(static_cast<IR::ScalarReg>(16), IR::U1(IR::Value(false)));
	ir.SetVectorReg(static_cast<IR::VectorReg>(kRegRetraceGroup), group);
	ir.SetVectorReg(static_cast<IR::VectorReg>(kRegRetraceChunk), ir.BitwiseAnd(entry, HalfRateConst(15)));
}

// rt_half=2 pass 2, after the pixel coordinates are formed: thread i shades listed pixel
// 64 * chunk + i; threads past the list get coordinates the guest's bounds check rejects.
void Translator::HalfRateRetraceRemap() {
	// Pass 2 re-shades the listed 8x8 quadrant of the tile at full rate with the guest's own lane
	// layout: thread (x, y) takes pixel (8 * (q & 1) + x, 8 * (q >> 1) + y). Lists of single edge
	// pixels came out dark however their lanes were arranged (c17_rtR1..R9); a coherent layout
	// shaded correctly (c17_rtR6, R10).
	const auto origin_x = ir.GetScalarReg(static_cast<IR::ScalarReg>(12));
	const auto origin_y = ir.GetScalarReg(static_cast<IR::ScalarReg>(13));
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginX), origin_x);
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginY), origin_y);
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegTileLive), HalfRateConst(1));
	const auto quadrant = ir.GetVectorReg(static_cast<IR::VectorReg>(kRegRetraceChunk));
	const auto qx = ir.ShiftLeftLogical(ir.BitwiseAnd(quadrant, HalfRateConst(1)), HalfRateConst(3));
	const auto qy = ir.ShiftLeftLogical(ir.BitwiseAnd(ir.ShiftRightLogical(quadrant, HalfRateConst(1)), HalfRateConst(1)), HalfRateConst(3));
	ir.SetVectorReg(static_cast<IR::VectorReg>(24), ir.IAdd(ir.IAdd(origin_x, qx), HalfRateLocal(0)));
	ir.SetVectorReg(static_cast<IR::VectorReg>(25), ir.IAdd(ir.IAdd(origin_y, qy), HalfRateLocal(1)));
}

// rt_half=2 diagnostic (KYTY_RT_HALF_CHECK): in re-trace iterations, the first active lane of the
// wave logs the guest light loop's state (pc 0x1de4: s33 < v17, v17 = s32 + v0, v0 = LDS count;
// pc 0x1df0: s10 = readfirstlane(v0)) at its 1st and 64th trip, into the tile's half-region entry
// (words 0..15 and 16..31; the half region is otherwise unused by rt_half=2).
void Translator::HalfRateLightLoopDump(uint32_t pc) {
	using O = IR::ValueOpcode;
	const auto counter_reg = static_cast<IR::VectorReg>(kRegLightIterations);
	auto       trips       = ir.GetVectorReg(counter_reg);
	if (pc == 0x1de4u) {
		trips = ir.Select(ir.GetExec(), ir.IAdd(trips, HalfRateConst(1)), trips);
		ir.SetVectorReg(counter_reg, trips);
	}
	const auto iteration = ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegIteration));
	const auto flat      = HalfRateFlatIndex();
	const auto first     = ir.IEqual(flat, IR::U32(ir.Emit(O::ReadFirstLane, {flat, ir.GetExec()})));
	const auto retrace   = ir.LogicalNot(ir.IEqual(iteration, HalfRateConst(0)));
	const auto at_1      = ir.IEqual(trips, HalfRateConst(1));
	const auto at_64     = ir.IEqual(trips, HalfRateConst(64));
	const auto tile_x    = ir.ShiftRightLogical(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginX)), HalfRateConst(4));
	const auto tile_y    = ir.ShiftRightLogical(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginY)), HalfRateConst(4));
	const auto inside    = ir.LogicalAnd(ir.ULessThan(tile_x, HalfRateConst(H::kCheckTilesX)), ir.ULessThan(tile_y, HalfRateConst(H::kCheckTilesY)));
	const auto write     = ir.LogicalAnd(ir.LogicalAnd(ir.GetExec(), first), ir.LogicalAnd(retrace, ir.LogicalAnd(inside, ir.LogicalOr(at_1, at_64))));
	const auto base      = ir.IAdd(ir.IAdd(HalfRateConst(H::kCheckRegionHalf * H::kCheckRegionDwords),
	                                       ir.IMul(ir.IAdd(ir.IMul(tile_y, HalfRateConst(H::kCheckTilesX)), tile_x), HalfRateConst(H::kCheckEntryDwords))),
	                              ir.Select(at_64, HalfRateConst(16), HalfRateConst(0)));
	const auto log = [&](uint32_t word, IR::U32 value) {
		ir.Emit(O::DebugLogStoreU32, {ir.IAdd(base, HalfRateConst(word)), value, write});
	};
	const auto exec_mask = BallotMask(ir.GetExec());
	if (pc == 0x1de4u) {
		const auto vcc_mask = BallotMask(ir.GetVcc());
		log(0, ir.IAdd(iteration, HalfRateConst(0x100u))); // marker: 0x100 + loop iteration
		log(1, trips);
		log(2, ir.GetScalarReg(static_cast<IR::ScalarReg>(33)));
		log(3, ir.GetVectorReg(static_cast<IR::VectorReg>(17)));
		log(4, ir.GetVectorReg(static_cast<IR::VectorReg>(0)));
		log(5, ir.GetScalarReg(static_cast<IR::ScalarReg>(32)));
		log(6, exec_mask[0]);
		log(7, exec_mask[1]);
		log(8, vcc_mask[0]);
		log(9, vcc_mask[1]);
		log(10, flat);
		log(11, ir.GetVectorReg(static_cast<IR::VectorReg>(24)));
		log(12, ir.GetVectorReg(static_cast<IR::VectorReg>(25)));
	} else {
		log(13, ir.GetScalarReg(static_cast<IR::ScalarReg>(10)));
		log(14, ir.GetScalarReg(static_cast<IR::ScalarReg>(35)));
		log(15, ir.GetScalarReg(static_cast<IR::ScalarReg>(36)));
	}
}

// rt_half=2, after the list barrier (in the pre block): save the registers the lighting body
// starts from, clear the re-trace list, and enter the loop header. Iteration 0 shades the
// even/even samples (coordinates from HalfRateRemap). Iteration k >= 1 shades listed edge pixels
// (k-1)*64 + thread, and threads past the list get coordinates the guest's bounds check rejects.
void Translator::HalfRateLoopEnter() {
	auto& saved = half_rate->loop_saved;
	saved.v.clear();
	saved.s.clear();
	for (uint32_t r = 0; r < HalfRatePlan::kLoopSavedVgprs; r++) saved.v.push_back(ir.GetVectorReg(static_cast<IR::VectorReg>(r)));
	saved.thread_bits.clear();
	saved.mask_tags.clear();
	for (uint32_t r = 0; r < HalfRatePlan::kLoopSavedSgprs; r++) {
		const auto reg = static_cast<IR::ScalarReg>(r);
		saved.s.push_back(ir.GetScalarReg(reg));
		saved.thread_bits.push_back(ir.GetThreadBitScalarReg(reg));
		saved.mask_tags.push_back(ir.GetScalarMaskTag(reg));
	}
	saved.vcc_lo = ir.GetVccLo();
	saved.vcc_hi = ir.GetVccHi();
	saved.scc    = ir.GetScc();
	saved.m0     = ir.GetM0();
	// The CFG structurizer's goto variables: an iteration must start with the values the first one
	// saw (a variable set only before the body would otherwise carry the last iteration's value).
	saved.goto_values.clear();
	for (const auto id: half_rate->goto_variables) saved.goto_values.push_back(ir.GetGotoVariable(id));
	const auto exec = ir.GetExec();
	const auto lead = ir.LogicalAnd(ir.IEqual(HalfRateLocal(0), HalfRateConst(0)), ir.IEqual(HalfRateLocal(1), HalfRateConst(0)));
	ir.SetExec(lead);
	WriteSharedU32(1, HalfRateConst(half_rate->adaptive_base_bytes), {HalfRateConst(0), IR::Value(0u), IR::Value(0u), IR::Value(0u)},
	               LdsWord(), current_pc);
	ir.SetExec(exec);
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegIteration), HalfRateConst(0));

	const auto& loop = half_rate->loop;
	ir.SetBlock(loop.header);
	const auto iteration = ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegIteration));
	const auto first     = ir.IEqual(iteration, HalfRateConst(0));
	const auto count     = IR::U32(LoadSharedU32(1, HalfRateConst(half_rate->adaptive_base_bytes), LdsWord(), current_pc));
	const auto index     = ir.IAdd(ir.IMul(ir.ISub(iteration, HalfRateConst(1)), HalfRateConst(H::kThreads)), HalfRateFlatIndex());
	const auto safe      = IR::U32(ir.Emit(IR::ValueOpcode::UMin32, {index, HalfRateConst(H::kAdaptiveListMax - 1u)}));
	const auto packed    = IR::U32(LoadSharedU32(1, ir.IAdd(HalfRateConst(half_rate->adaptive_base_bytes + 16u),
	                                                       ir.ShiftLeftLogical(safe, HalfRateConst(2))),
	                                             LdsWord(), current_pc));
	const auto listed    = ir.ULessThan(index, count);
	const auto outside   = HalfRateConst(0xffffffffu);
	const auto x = ir.IAdd(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginX)), ir.BitwiseAnd(packed, HalfRateConst(15)));
	const auto y = ir.IAdd(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginY)),
	                       ir.BitwiseAnd(ir.ShiftRightLogical(packed, HalfRateConst(4)), HalfRateConst(15)));
	const auto v24 = ir.GetVectorReg(static_cast<IR::VectorReg>(24));
	const auto v25 = ir.GetVectorReg(static_cast<IR::VectorReg>(25));
	// Diagnostic: rt_half=2 with rt_fill=0 lists edge pixels but re-traces none (iterations run, every
	// thread outside the screen).
	const auto take = half_rate->fill_mode == H::kFillOff ? IR::U1(IR::Value(false)) : listed;
	ir.SetVectorReg(static_cast<IR::VectorReg>(24), ir.Select(first, v24, ir.Select(take, x, outside)));
	ir.SetVectorReg(static_cast<IR::VectorReg>(25), ir.Select(first, v25, ir.Select(take, y, outside)));
	ir.SetExec(IR::U1(IR::Value(true)));
	ir.SetBlock(loop.body_entry);
}

// rt_half=2, before s_endpgm: the body's exits meet in the merge block. The first iteration fills
// (listing edge pixels), the latch restores the body's starting registers and loops while listed
// pixels remain; the exit block leads to the s_endpgm block.
void Translator::HalfRateLoopExit() {
	using O = IR::ValueOpcode;
	const auto& loop = half_rate->loop;
	ir.SetBlock(loop.merge);
	const auto iteration = ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegIteration));
	const auto first     = ir.IEqual(iteration, HalfRateConst(0));
	loop.merge->condition = first;
	ir.Emit(O::Reference, {first});

	ir.SetBlock(loop.fill);
	HalfRateReconstruct();
	ir.Emit(O::Barrier); // the list count is final

	ir.SetBlock(loop.fill_merge);
	ir.SetBlock(loop.latch);
	const auto& saved = half_rate->loop_saved;
	for (uint32_t r = 0; r < saved.v.size(); r++) ir.SetVectorReg(static_cast<IR::VectorReg>(r), saved.v[r]);
	for (uint32_t r = 0; r < saved.s.size(); r++) {
		const auto reg = static_cast<IR::ScalarReg>(r);
		ir.SetScalarReg(reg, saved.s[r]);
		ir.SetThreadBitScalarReg(reg, saved.thread_bits[r]);
		ir.SetScalarMaskTag(reg, saved.mask_tags[r]);
	}
	ir.SetVccLo(saved.vcc_lo);
	ir.SetVccHi(saved.vcc_hi);
	ir.SetScc(saved.scc);
	ir.SetM0(saved.m0);
	for (size_t i = 0; i < saved.goto_values.size(); i++) ir.SetGotoVariable(half_rate->goto_variables[i], saved.goto_values[i]);
	ir.SetExec(IR::U1(IR::Value(true)));
	const auto next  = ir.IAdd(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegIteration)), HalfRateConst(1));
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegIteration), next);
	const auto count = IR::U32(LoadSharedU32(1, HalfRateConst(half_rate->adaptive_base_bytes), LdsWord(), current_pc));
	auto trips = ir.IAdd(HalfRateConst(1), ir.ShiftRightLogical(ir.IAdd(count, HalfRateConst(H::kThreads - 1u)), HalfRateConst(6)));
	if (half_rate->fill_mode == H::kFillQuarter) {
		// Diagnostic: rt_half=2 with rt_fill=99 re-traces at most the first 64 listed pixels.
		trips = IR::U32(ir.Emit(O::UMin32, {trips, HalfRateConst(2)}));
	}
	const auto again = ir.ULessThan(next, trips);
	loop.latch->condition = again;
	ir.Emit(O::Reference, {again});

	ir.SetBlock(loop.exit);
	ir.SetBlock(loop.end);
}

// Demon's Souls SunShadowResolve (0xba9b4c16e6c5919a): each 8x8 host workgroup covers a 16x16
// screen super-tile (4x fewer Wave64s). Each thread shades the even/even pixel of its 2x2 and
// reconstructs the remaining 3 pixels via reverse-Z depth-bilateral filtering from LDS samples.
void Translator::DsSunShadowRemap() {
	const auto wg_x = IR::U32(ir.Emit(IR::ValueOpcode::GetBuiltin,
	                                  {IR::Value(static_cast<uint32_t>(IR::StageInputKind::WorkgroupId)), IR::Value(0u)}));
	const auto wg_y = IR::U32(ir.Emit(IR::ValueOpcode::GetBuiltin,
	                                  {IR::Value(static_cast<uint32_t>(IR::StageInputKind::WorkgroupId)), IR::Value(1u)}));
	const auto origin_x = ir.ShiftLeftLogical(wg_x, HalfRateConst(4));
	const auto origin_y = ir.ShiftLeftLogical(wg_y, HalfRateConst(4));
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginX), origin_x);
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginY), origin_y);
	ir.SetVectorReg(static_cast<IR::VectorReg>(16),
	                ir.IAdd(origin_x, ir.ShiftLeftLogical(HalfRateLocal(0), HalfRateConst(1))));
	ir.SetVectorReg(static_cast<IR::VectorReg>(17),
	                ir.IAdd(origin_y, ir.ShiftLeftLogical(HalfRateLocal(1), HalfRateConst(1))));
}

void Translator::DsSunShadowReconstruct() {
	using O = IR::ValueOpcode;
	ir.Emit(O::Barrier);
	ir.SetExec(IR::U1(IR::Value(true)));

	const auto f   = [&](IR::U32 bits) { return ir.BitCastF32(bits); };
	const auto add = [&](IR::F32 a, IR::F32 b) { return HalfRateFloatOp(O::FPAdd32, a, b); };
	const auto sub = [&](IR::F32 a, IR::F32 b) { return HalfRateFloatOp(O::FPSub32, a, b); };
	const auto mul = [&](IR::F32 a, IR::F32 b) { return HalfRateFloatOp(O::FPMul32, a, b); };
	const auto rcp = [&](IR::F32 a) { return IR::F32(ir.Emit(O::FPRecip32, {a})); };
	const auto abs = [&](IR::F32 a) { return IR::F32(ir.Emit(O::FPAbs32, {a})); };
	const auto one = HalfRateFloat(1.0f);
	const auto falloff = [&](IR::F32 t) { return rcp(add(one, mul(t, t))); };

	const auto bx       = ir.ShiftLeftLogical(HalfRateLocal(0), HalfRateConst(1));
	const auto by       = ir.ShiftLeftLogical(HalfRateLocal(1), HalfRateConst(1));
	const auto origin_x = ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginX));
	const auto origin_y = ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginY));

	const std::array<std::pair<uint32_t, uint32_t>, 3> offsets {{{1u, 0u}, {0u, 1u}, {1u, 1u}}};
	for (const auto [dx_pixel, dy_pixel]: offsets) {
		const auto tx = ir.IAdd(bx, HalfRateConst(dx_pixel));
		const auto ty = ir.IAdd(by, HalfRateConst(dy_pixel));
		ir.SetVectorReg(static_cast<IR::VectorReg>(16), ir.IAdd(origin_x, tx));
		ir.SetVectorReg(static_cast<IR::VectorReg>(17), ir.IAdd(origin_y, ty));
		TranslateInstruction(half_rate->depth_desc);
		TranslateInstruction(half_rate->depth_load);

		const auto own_d     = f(ir.GetVectorReg(static_cast<IR::VectorReg>(2)));
		const auto non_sky   = IR::U1(ir.Emit(O::FPOrdGreaterThan32, {abs(own_d), HalfRateFloat(0.0f)}));
		const auto own_scale = rcp(HalfRateFloatOp(O::FPMax32, abs(own_d), HalfRateFloat(1e-6f)));
		const auto ftx       = IR::F32(ir.Emit(O::ConvertF32U32, {tx}));
		const auto fty       = IR::F32(ir.Emit(O::ConvertF32U32, {ty}));

		auto c0     = HalfRateFloat(0.0f);
		auto c1     = HalfRateFloat(0.0f);
		auto weight = HalfRateFloat(0.0f);
		const std::vector<uint32_t> xs = dx_pixel != 0u ? std::vector<uint32_t> {0u, 2u} : std::vector<uint32_t> {0u};
		const std::vector<uint32_t> ys = dy_pixel != 0u ? std::vector<uint32_t> {0u, 2u} : std::vector<uint32_t> {0u};
		for (const uint32_t oy: ys) {
			for (const uint32_t ox: xs) {
				const auto cx      = ir.IAdd(bx, HalfRateConst(ox));
				const auto cy      = ir.IAdd(by, HalfRateConst(oy));
				const auto in_tile = ir.LogicalAnd(ir.ULessThan(cx, HalfRateConst(kLastSample + 1u)),
				                                   ir.ULessThan(cy, HalfRateConst(kLastSample + 1u)));
				const auto safe_x  = IR::U32(ir.Emit(O::UMin32, {cx, HalfRateConst(kLastSample)}));
				const auto safe_y  = IR::U32(ir.Emit(O::UMin32, {cy, HalfRateConst(kLastSample)}));
				const auto index   = ir.IAdd(ir.ShiftRightLogical(safe_x, HalfRateConst(1)),
				                             ir.ShiftLeftLogical(ir.ShiftRightLogical(safe_y, HalfRateConst(1)), HalfRateConst(3)));
				const auto dx      = sub(ftx, IR::F32(ir.Emit(O::ConvertF32U32, {safe_x})));
				const auto dy      = sub(fty, IR::F32(ir.Emit(O::ConvertF32U32, {safe_y})));
				const auto spatial = rcp(add(one, mul(add(mul(dx, dx), mul(dy, dy)), HalfRateFloat(kSpatialScale))));
				const auto s_d     = f(HalfRateLoad(Depth, index));
				const auto depth_w = falloff(mul(mul(abs(sub(s_d, own_d)), own_scale), HalfRateFloat(kDepthSharpness)));
				const auto w       = IR::F32(ir.Emit(O::SelectF32, {in_tile, mul(spatial, depth_w), HalfRateFloat(0.0f)}));
				c0     = IR::F32(ir.Emit(O::FPFma32, {w, f(HalfRateLoad(Color + 0u, index)), c0}));
				c1     = IR::F32(ir.Emit(O::FPFma32, {w, f(HalfRateLoad(Color + 1u, index)), c1}));
				weight = add(weight, w);
			}
		}
		const auto any   = IR::U1(ir.Emit(O::FPOrdGreaterThan32, {weight, HalfRateFloat(0.0f)}));
		const auto scale = IR::F32(ir.Emit(O::SelectF32, {any, rcp(HalfRateFloatOp(O::FPMax32, weight, HalfRateFloat(1e-37f))), HalfRateFloat(0.0f)}));
		const auto out0  = IR::F32(ir.Emit(O::SelectF32, {non_sky, mul(c0, scale), one}));
		const auto out1  = IR::F32(ir.Emit(O::SelectF32, {non_sky, mul(c1, scale), one}));
		ir.SetVectorReg(static_cast<IR::VectorReg>(0), ir.BitCastU32(out0));
		ir.SetVectorReg(static_cast<IR::VectorReg>(1), ir.BitCastU32(out1));
		TranslateInstruction(half_rate->color_desc);
		TranslateInstruction(half_rate->color_store);
	}
}

// Demon's Souls 4-tile-packed adaptive HalfRateTiles for the 5 retail deferred lighting shaders.
// Each 8x8 Wave64 packs 4 independent 8x8 guest tiles (subtile = lane >> 4, one 16-lane AMD DPP
// row per tile) using a DPP-safe 2-bit swizzle:
//   sx = lane & 3                                  (0..3 -> even local X = sx*2)
//   sy = ((lane >> 2) & 1) * 2 + ((lane >> 3) & 1) (0..3 -> even local Y = sy*2)
// So quad_perm:[1,0,3,2] (lane^1) pairs horizontal neighbors and row_ror:8 (lane^8) pairs vertical
// neighbors strictly within the same 16-lane subtile.
// Sample LDS index is contiguous per subtile: (subtile << 4) | (sy << 2) | sx.
IR::U32 Translator::DsLightingSampleIndex() {
	const auto lane    = HalfRateFlatIndex();
	const auto subtile = ir.ShiftRightLogical(lane, HalfRateConst(4));
	const auto sx      = ir.BitwiseAnd(lane, HalfRateConst(3));
	const auto sy      = ir.BitwiseOr(ir.ShiftLeftLogical(ir.BitwiseAnd(ir.ShiftRightLogical(lane, HalfRateConst(2)), HalfRateConst(1)), HalfRateConst(1)),
	                                  ir.BitwiseAnd(ir.ShiftRightLogical(lane, HalfRateConst(3)), HalfRateConst(1)));
	return ir.BitwiseOr(ir.ShiftLeftLogical(subtile, HalfRateConst(4)),
	                    ir.BitwiseOr(ir.ShiftLeftLogical(sy, HalfRateConst(2)), sx));
}

void Translator::DsLightingPass2Group() {
	const auto idx = ir.IAdd(HalfRateConst(4),
	                         IR::U32(ir.Emit(IR::ValueOpcode::UMin32,
	                                         {HalfRateWorkgroupId(), HalfRateConst(H::kRetraceEntries - 1u)})));
	const auto guest_wg = IR::U32(ir.Emit(IR::ValueOpcode::RetraceLoadU32, {idx}));
	ir.SetScalarReg(static_cast<IR::ScalarReg>(2), guest_wg);
	ir.SetScalarMaskTag(static_cast<IR::ScalarReg>(2), IR::U1(IR::Value(false)));
}

void Translator::DsLightingEntry() {
	const auto lane     = HalfRateFlatIndex();
	const auto subtile  = ir.ShiftRightLogical(lane, HalfRateConst(4));
	const auto guest_wg = ir.BitwiseOr(ir.ShiftLeftLogical(HalfRateWorkgroupId(), HalfRateConst(2)), subtile);
	const auto orig_wg  = IR::U32(ir.Emit(IR::ValueOpcode::RetraceLoadU32, {HalfRateConst(3)}));
	const auto in_range = ir.ULessThan(guest_wg, orig_wg);
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegDsGuestWg), guest_wg);
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegDsInRange), ir.Select(in_range, HalfRateConst(1), HalfRateConst(0)));
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegExtentX), HalfRateConst(0));
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegExtentY), HalfRateConst(0));
	HalfRateStash(Valid, DsLightingSampleIndex(), HalfRateConst(0));
	const auto exec = ir.GetExec();
	ir.SetExec(ir.IEqual(lane, HalfRateConst(0)));
	WriteSharedU32(1, HalfRateConst(half_rate->adaptive_base_bytes), {HalfRateConst(0), IR::Value(0u), IR::Value(0u), IR::Value(0u)},
	               LdsWord(), current_pc);
	ir.SetExec(exec);
}

void Translator::DsLightingWgHook() {
	const auto* ds       = half_rate->ds_lighting;
	const auto  in_range = ir.INotEqual(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegDsInRange)), HalfRateConst(0));
	const auto  safe_wg  = ir.Select(in_range, ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegDsGuestWg)), HalfRateConst(0));
	if (ds->family_b) {
		// After `v_add_nc_u32 v2, s2, v2`: replace s2 contribution with safe_wg.
		const auto v2 = ir.GetVectorReg(static_cast<IR::VectorReg>(2));
		const auto s2 = ir.GetScalarReg(static_cast<IR::ScalarReg>(2));
		ir.SetVectorReg(static_cast<IR::VectorReg>(2), ir.IAdd(ir.ISub(v2, s2), safe_wg));
	} else {
		// After `v_lshl_add_u32 v0, s2, 3, v0`: inject per-subtile safe_wg and swizzled (2*sx, 2*sy).
		const auto lane = HalfRateFlatIndex();
		const auto sx   = ir.BitwiseAnd(lane, HalfRateConst(3));
		const auto sy   = ir.BitwiseOr(ir.ShiftLeftLogical(ir.BitwiseAnd(ir.ShiftRightLogical(lane, HalfRateConst(2)), HalfRateConst(1)), HalfRateConst(1)),
		                               ir.BitwiseAnd(ir.ShiftRightLogical(lane, HalfRateConst(3)), HalfRateConst(1)));
		ir.SetVectorReg(static_cast<IR::VectorReg>(0),
		                ir.BitwiseOr(ir.ShiftLeftLogical(safe_wg, HalfRateConst(3)), ir.ShiftLeftLogical(sx, HalfRateConst(1))));
		ir.SetVectorReg(static_cast<IR::VectorReg>(1), ir.ShiftLeftLogical(sy, HalfRateConst(1)));
	}
}

void Translator::DsLightingTileLoad() {
	// Family B only: after `buffer_load_format_x v2, v2, s[8:11]`, compute per-lane (tile_ox, tile_oy)
	// in VGPRs so we bypass the shader's `v_readfirstlane_b32` scalar division.
	const auto tile_id = ir.GetVectorReg(static_cast<IR::VectorReg>(2));
	const auto tiles_w = IR::U32(ir.Emit(IR::ValueOpcode::UMax32,
	                                     {ir.GetScalarReg(static_cast<IR::ScalarReg>(12)), HalfRateConst(1)}));
	const auto tile_y  = IR::U32(ir.Emit(IR::ValueOpcode::UDiv32, {tile_id, tiles_w}));
	const auto tile_x  = ir.ISub(tile_id, ir.IMul(tile_y, tiles_w));
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginX), ir.ShiftLeftLogical(tile_x, HalfRateConst(3)));
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginY), ir.ShiftLeftLogical(tile_y, HalfRateConst(3)));
}

void Translator::DsLightingCoordX() {
	const auto* ds       = half_rate->ds_lighting;
	const auto  in_range = ir.INotEqual(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegDsInRange)), HalfRateConst(0));
	const auto  rx       = static_cast<IR::VectorReg>(ds->coord_x_reg);
	if (ds->family_b) {
		const auto lane = HalfRateFlatIndex();
		const auto sx   = ir.BitwiseAnd(lane, HalfRateConst(3));
		const auto px   = ir.IAdd(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginX)),
		                          ir.ShiftLeftLogical(sx, HalfRateConst(1)));
		ir.SetVectorReg(rx, ir.Select(in_range, px, HalfRateConst(0xffffffffu)));
	} else {
		const auto px = ir.GetVectorReg(rx);
		ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginX), ir.BitwiseAnd(px, HalfRateConst(~7u)));
		ir.SetVectorReg(rx, ir.Select(in_range, px, HalfRateConst(0xffffffffu)));
	}
}

void Translator::DsLightingCoordY() {
	const auto* ds       = half_rate->ds_lighting;
	const auto  in_range = ir.INotEqual(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegDsInRange)), HalfRateConst(0));
	const auto  ry       = static_cast<IR::VectorReg>(ds->coord_y_reg);
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegExtentX), ir.GetScalarReg(static_cast<IR::ScalarReg>(13)));
	ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegExtentY), ir.GetScalarReg(static_cast<IR::ScalarReg>(14)));
	if (ds->family_b) {
		const auto lane = HalfRateFlatIndex();
		const auto sy   = ir.BitwiseOr(ir.ShiftLeftLogical(ir.BitwiseAnd(ir.ShiftRightLogical(lane, HalfRateConst(2)), HalfRateConst(1)), HalfRateConst(1)),
		                               ir.BitwiseAnd(ir.ShiftRightLogical(lane, HalfRateConst(3)), HalfRateConst(1)));
		const auto py   = ir.IAdd(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginY)),
		                          ir.ShiftLeftLogical(sy, HalfRateConst(1)));
		ir.SetVectorReg(ry, ir.Select(in_range, py, HalfRateConst(0xffffffffu)));
	} else {
		const auto py = ir.GetVectorReg(ry);
		ir.SetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginY), ir.BitwiseAnd(py, HalfRateConst(~7u)));
		ir.SetVectorReg(ry, ir.Select(in_range, py, HalfRateConst(0xffffffffu)));
	}
}

void Translator::DsLightingReconstruct() {
	using O = IR::ValueOpcode;
	const auto* ds = half_rate->ds_lighting;
	ir.Emit(O::Barrier);
	ir.SetExec(IR::U1(IR::Value(true)));

	const auto f   = [&](IR::U32 bits) { return ir.BitCastF32(bits); };
	const auto u2f = [&](IR::U32 v) { return IR::F32(ir.Emit(O::ConvertF32U32, {v})); };
	const auto add = [&](IR::F32 a, IR::F32 b) { return HalfRateFloatOp(O::FPAdd32, a, b); };
	const auto sub = [&](IR::F32 a, IR::F32 b) { return HalfRateFloatOp(O::FPSub32, a, b); };
	const auto mul = [&](IR::F32 a, IR::F32 b) { return HalfRateFloatOp(O::FPMul32, a, b); };
	const auto rcp = [&](IR::F32 a) { return IR::F32(ir.Emit(O::FPRecip32, {a})); };
	const auto abs = [&](IR::F32 a) { return IR::F32(ir.Emit(O::FPAbs32, {a})); };
	const auto one = HalfRateFloat(1.0f);
	const auto falloff = [&](IR::F32 t) { return rcp(add(one, mul(t, t))); };
	const auto restore_root = [&]() {
		ir.SetScalarReg(static_cast<IR::ScalarReg>(0), ir.GetUserData(static_cast<IR::ScalarReg>(0)));
		ir.SetScalarMaskTag(static_cast<IR::ScalarReg>(0), IR::U1(IR::Value(false)));
		ir.SetScalarReg(static_cast<IR::ScalarReg>(1), ir.GetUserData(static_cast<IR::ScalarReg>(1)));
		ir.SetScalarMaskTag(static_cast<IR::ScalarReg>(1), IR::U1(IR::Value(false)));
	};

	const auto lane       = HalfRateFlatIndex();
	const auto subtile    = ir.ShiftRightLogical(lane, HalfRateConst(4));
	const auto subtile_16 = ir.ShiftLeftLogical(subtile, HalfRateConst(4));
	const auto sx         = ir.BitwiseAnd(lane, HalfRateConst(3));
	const auto sy         = ir.BitwiseOr(ir.ShiftLeftLogical(ir.BitwiseAnd(ir.ShiftRightLogical(lane, HalfRateConst(2)), HalfRateConst(1)), HalfRateConst(1)),
	                                     ir.BitwiseAnd(ir.ShiftRightLogical(lane, HalfRateConst(3)), HalfRateConst(1)));
	const auto bx         = ir.ShiftLeftLogical(sx, HalfRateConst(1));
	const auto by         = ir.ShiftLeftLogical(sy, HalfRateConst(1));
	const auto origin_x   = ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginX));
	const auto origin_y   = ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegOriginY));
	const auto extent_x   = ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegExtentX));
	const auto extent_y   = ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegExtentY));
	const auto in_range   = ir.INotEqual(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegDsInRange)), HalfRateConst(0));
	const auto rx         = static_cast<IR::VectorReg>(ds->coord_x_reg);
	const auto ry         = static_cast<IR::VectorReg>(ds->coord_y_reg);

	// Phase 1: evaluate the 3 odd pixels of each 2x2 using joint depth + normal/roughness + albedo
	// bilateral weights within the same 4x4 subtile, and vote subtile edges into lds_edge_mask.
	restore_root();
	TranslateInstruction(half_rate->srt0_load);

	std::array<IR::U1, 3>  odd_lit {};
	std::array<IR::F32, 3> odd_dr {}, odd_dg {}, odd_db {}, odd_luma {};
	auto                   lane_edge = IR::U1(IR::Value(false));
	const std::array<std::pair<uint32_t, uint32_t>, 3> offsets {{{1u, 0u}, {0u, 1u}, {1u, 1u}}};
	const auto inv4095 = HalfRateFloat(1.0f / 4095.0f);
	const auto inv255  = HalfRateFloat(1.0f / 255.0f);

	for (uint32_t p = 0; p < 3u; ++p) {
		const auto [dx_px, dy_px] = offsets[p];
		const auto tx     = ir.IAdd(bx, HalfRateConst(dx_px));
		const auto ty     = ir.IAdd(by, HalfRateConst(dy_px));
		const auto px     = ir.IAdd(origin_x, tx);
		const auto py     = ir.IAdd(origin_y, ty);
		const auto inside = ir.LogicalAnd(in_range, ir.LogicalAnd(ir.ULessThan(px, extent_x), ir.ULessThan(py, extent_y)));
		ir.SetExec(inside);
		ir.SetVectorReg(rx, px);
		ir.SetVectorReg(ry, py);
		TranslateInstruction(half_rate->material_desc);
		TranslateInstruction(half_rate->material_load);
		const auto mat = ir.GetVectorReg(static_cast<IR::VectorReg>(ds->mat_reg));
		const auto lit = ir.LogicalAnd(inside, ir.INotEqual(ir.BitwiseAnd(mat, HalfRateConst(64)), HalfRateConst(0)));
		odd_lit[p]     = lit;

		ir.SetExec(lit);
		TranslateInstruction(half_rate->depth_desc);
		TranslateInstruction(half_rate->depth_load);
		const auto own_d     = f(ir.GetVectorReg(static_cast<IR::VectorReg>(ds->depth_reg)));
		const auto own_scale = rcp(HalfRateFloatOp(O::FPMax32, abs(own_d), HalfRateFloat(1e-6f)));

		TranslateInstruction(half_rate->gbuffer_desc);
		ir.SetVectorReg(static_cast<IR::VectorReg>(ds->gbuf1_layer_reg), HalfRateConst(1));
		TranslateInstruction(half_rate->gbuffer_load);
		const auto own_g1 = ir.GetVectorReg(static_cast<IR::VectorReg>(ds->gbuf1_reg));
		ir.SetVectorReg(static_cast<IR::VectorReg>(ds->gbuf0_layer_reg), HalfRateConst(0));
		TranslateInstruction(half_rate->gbuffer_load0);
		const auto own_g0 = ir.GetVectorReg(static_cast<IR::VectorReg>(ds->gbuf0_reg));

		const auto own_nx = mul(u2f(ir.BitwiseAnd(own_g1, HalfRateConst(0xfffu))), inv4095);
		const auto own_ny = mul(u2f(ir.BitwiseAnd(ir.ShiftRightLogical(own_g1, HalfRateConst(12)), HalfRateConst(0xfffu))), inv4095);
		const auto own_rg = mul(u2f(ir.ShiftRightLogical(own_g1, HalfRateConst(24))), inv255);
		const auto own_ar = mul(u2f(ir.BitwiseAnd(own_g0, HalfRateConst(0xffu))), inv255);
		const auto own_ag = mul(u2f(ir.BitwiseAnd(ir.ShiftRightLogical(own_g0, HalfRateConst(8)), HalfRateConst(0xffu))), inv255);
		const auto own_ab = mul(u2f(ir.BitwiseAnd(ir.ShiftRightLogical(own_g0, HalfRateConst(16)), HalfRateConst(0xffu))), inv255);

		auto cr       = HalfRateFloat(0.0f);
		auto cg       = HalfRateFloat(0.0f);
		auto cb       = HalfRateFloat(0.0f);
		auto cl       = HalfRateFloat(0.0f);
		auto weight   = HalfRateFloat(0.0f);
		auto best_sim = HalfRateFloat(0.0f);
		auto lum_min  = HalfRateFloat(3.0e38f);
		auto lum_max  = HalfRateFloat(0.0f);

		const std::vector<uint32_t> xs = dx_px != 0u ? std::vector<uint32_t> {0u, 1u} : std::vector<uint32_t> {0u};
		const std::vector<uint32_t> ys = dy_px != 0u ? std::vector<uint32_t> {0u, 1u} : std::vector<uint32_t> {0u};
		for (const uint32_t oy: ys) {
			for (const uint32_t ox: xs) {
				const auto nx_i = ir.IAdd(sx, HalfRateConst(ox));
				const auto ny_i = ir.IAdd(sy, HalfRateConst(oy));
				const auto in_t = ir.LogicalAnd(ir.ULessThan(nx_i, HalfRateConst(4)), ir.ULessThan(ny_i, HalfRateConst(4)));
				const auto s_x  = IR::U32(ir.Emit(O::UMin32, {nx_i, HalfRateConst(3)}));
				const auto s_y  = IR::U32(ir.Emit(O::UMin32, {ny_i, HalfRateConst(3)}));
				const auto sidx = ir.BitwiseOr(subtile_16, ir.BitwiseOr(ir.ShiftLeftLogical(s_y, HalfRateConst(2)), s_x));
				const auto vld  = ir.LogicalAnd(in_t, ir.IEqual(HalfRateLoad(Valid, sidx), HalfRateConst(1)));

				const auto s_d  = f(HalfRateLoad(Depth, sidx));
				const auto dw   = falloff(mul(mul(abs(sub(s_d, own_d)), own_scale), HalfRateFloat(kDepthSharpness)));
				const auto s_g1 = HalfRateLoad(Gbuffer + 1u, sidx);
				const auto s_g0 = HalfRateLoad(Gbuffer + 0u, sidx);
				const auto dnx  = sub(mul(u2f(ir.BitwiseAnd(s_g1, HalfRateConst(0xfffu))), inv4095), own_nx);
				const auto dny  = sub(mul(u2f(ir.BitwiseAnd(ir.ShiftRightLogical(s_g1, HalfRateConst(12)), HalfRateConst(0xfffu))), inv4095), own_ny);
				const auto drg  = sub(mul(u2f(ir.ShiftRightLogical(s_g1, HalfRateConst(24))), inv255), own_rg);
				const auto nw   = falloff(mul(add(add(mul(dnx, dnx), mul(dny, dny)), mul(drg, drg)), HalfRateFloat(40.0f)));
				const auto dar  = sub(mul(u2f(ir.BitwiseAnd(s_g0, HalfRateConst(0xffu))), inv255), own_ar);
				const auto dag  = sub(mul(u2f(ir.BitwiseAnd(ir.ShiftRightLogical(s_g0, HalfRateConst(8)), HalfRateConst(0xffu))), inv255), own_ag);
				const auto dab  = sub(mul(u2f(ir.BitwiseAnd(ir.ShiftRightLogical(s_g0, HalfRateConst(16)), HalfRateConst(0xffu))), inv255), own_ab);
				const auto aw   = falloff(mul(add(add(mul(dar, dar), mul(dag, dag)), mul(dab, dab)), HalfRateFloat(24.0f)));
				const auto sim  = mul(mul(dw, nw), aw);
				const auto w    = IR::F32(ir.Emit(O::SelectF32, {vld, sim, HalfRateFloat(0.0f)}));
				best_sim        = HalfRateFloatOp(O::FPMax32, best_sim, w);

				const auto sr  = f(HalfRateLoad(Color + 0u, sidx));
				const auto sg  = f(HalfRateLoad(Color + 1u, sidx));
				const auto sb  = f(HalfRateLoad(Color + 2u, sidx));
				const auto lum = add(add(mul(sr, HalfRateFloat(0.2126f)), mul(sg, HalfRateFloat(0.7152f))),
				                     mul(sb, HalfRateFloat(0.0722f)));
				lum_min = IR::F32(ir.Emit(O::SelectF32, {vld, HalfRateFloatOp(O::FPMin32, lum_min, lum), lum_min}));
				lum_max = IR::F32(ir.Emit(O::SelectF32, {vld, HalfRateFloatOp(O::FPMax32, lum_max, lum), lum_max}));

				cr = IR::F32(ir.Emit(O::FPFma32, {w, sr, cr}));
				cg = IR::F32(ir.Emit(O::FPFma32, {w, sg, cg}));
				cb = IR::F32(ir.Emit(O::FPFma32, {w, sb, cb}));
				if (ds->family_b) {
					cl = IR::F32(ir.Emit(O::FPFma32, {w, f(HalfRateLoad(Luma, sidx)), cl}));
				}
				weight = add(weight, w);
			}
		}
		const auto any    = IR::U1(ir.Emit(O::FPOrdGreaterThan32, {weight, HalfRateFloat(0.0f)}));
		const auto scale  = IR::F32(ir.Emit(O::SelectF32, {any, rcp(HalfRateFloatOp(O::FPMax32, weight, HalfRateFloat(1e-37f))), HalfRateFloat(0.0f)}));
		odd_dr[p]         = mul(cr, scale);
		odd_dg[p]         = mul(cg, scale);
		odd_db[p]         = mul(cb, scale);
		odd_luma[p]       = mul(cl, scale);

		const auto lum_diff   = sub(lum_max, lum_min);
		const auto spread     = mul(lum_diff, rcp(HalfRateFloatOp(O::FPMax32, lum_max, HalfRateFloat(0.02f))));
		const auto has_cand   = IR::U1(ir.Emit(O::FPOrdGreaterThanEqual32, {lum_max, lum_min}));
		const auto sim_edge   = IR::U1(ir.Emit(O::FPOrdLessThan32, {best_sim, HalfRateFloat(0.35f)}));
		const auto lum_edge   = ir.LogicalAnd(has_cand,
		                                      ir.LogicalAnd(IR::U1(ir.Emit(O::FPOrdGreaterThan32, {lum_diff, HalfRateFloat(0.01f)})),
		                                                    IR::U1(ir.Emit(O::FPOrdGreaterThan32, {spread, HalfRateFloat(0.12f)}))));
		lane_edge = ir.LogicalOr(lane_edge, ir.LogicalAnd(lit, ir.LogicalOr(sim_edge, lum_edge)));
	}

	ir.SetExec(IR::U1(IR::Value(true)));
	ir.Emit(O::SharedAtomicOr32,
	        {HalfRateConst(half_rate->adaptive_base_bytes), ir.ShiftLeftLogical(HalfRateConst(1), subtile),
	         ir.LogicalAnd(in_range, lane_edge)},
	        AddMemoryInfo(LdsWord(), current_pc));
	ir.Emit(O::Barrier);

	// Phase 2: non-edge subtiles write even + 3 odd pixels; edge subtiles leave target untouched
	// and append guest_wg so Pass 2 shades them natively at full 8x8 rate.
	const auto edge_mask = IR::U32(LoadSharedU32(1, HalfRateConst(half_rate->adaptive_base_bytes), LdsWord(), current_pc));
	const auto is_edge   = ir.INotEqual(ir.BitwiseAnd(edge_mask, ir.ShiftLeftLogical(HalfRateConst(1), subtile)), HalfRateConst(0));
	const auto non_edge  = ir.LogicalAnd(in_range, ir.LogicalNot(is_edge));

	restore_root();
	TranslateInstruction(half_rate->srt8_load);
	TranslateInstruction(half_rate->color_desc);
	if (ds->family_b) {
		TranslateInstruction(half_rate->luma_desc);
	}

	// Store even/even pixel from saved old_rgb + LDS delta_rgb.
	const auto sidx       = DsLightingSampleIndex();
	const auto even_valid = ir.LogicalAnd(non_edge, ir.IEqual(HalfRateLoad(Valid, sidx), HalfRateConst(1)));
	ir.SetExec(even_valid);
	ir.SetVectorReg(rx, ir.IAdd(origin_x, bx));
	ir.SetVectorReg(ry, ir.IAdd(origin_y, by));
	ir.SetVectorReg(static_cast<IR::VectorReg>(0), ir.BitCastU32(add(f(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegDsOldR))), f(HalfRateLoad(Color + 0u, sidx)))));
	ir.SetVectorReg(static_cast<IR::VectorReg>(1), ir.BitCastU32(add(f(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegDsOldG))), f(HalfRateLoad(Color + 1u, sidx)))));
	ir.SetVectorReg(static_cast<IR::VectorReg>(2), ir.BitCastU32(add(f(ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegDsOldB))), f(HalfRateLoad(Color + 2u, sidx)))));
	ir.SetVectorReg(static_cast<IR::VectorReg>(3), HalfRateConst(0));
	TranslateInstruction(half_rate->color_store);
	if (ds->family_b) {
		ir.SetVectorReg(static_cast<IR::VectorReg>(ds->luma_reg), HalfRateLoad(Luma, sidx));
		TranslateInstruction(half_rate->luma_store);
	}

	// Store 3 odd pixels of each non-edge subtile.
	for (uint32_t p = 0; p < 3u; ++p) {
		const auto [dx_px, dy_px] = offsets[p];
		const auto write_odd      = ir.LogicalAnd(non_edge, odd_lit[p]);
		ir.SetExec(write_odd);
		ir.SetVectorReg(rx, ir.IAdd(origin_x, ir.IAdd(bx, HalfRateConst(dx_px))));
		ir.SetVectorReg(ry, ir.IAdd(origin_y, ir.IAdd(by, HalfRateConst(dy_px))));
		TranslateInstruction(half_rate->color_load);
		ir.SetVectorReg(static_cast<IR::VectorReg>(0), ir.BitCastU32(add(f(ir.GetVectorReg(static_cast<IR::VectorReg>(0))), odd_dr[p])));
		ir.SetVectorReg(static_cast<IR::VectorReg>(1), ir.BitCastU32(add(f(ir.GetVectorReg(static_cast<IR::VectorReg>(1))), odd_dg[p])));
		ir.SetVectorReg(static_cast<IR::VectorReg>(2), ir.BitCastU32(add(f(ir.GetVectorReg(static_cast<IR::VectorReg>(2))), odd_db[p])));
		ir.SetVectorReg(static_cast<IR::VectorReg>(3), HalfRateConst(0));
		TranslateInstruction(half_rate->color_store);
		if (ds->family_b) {
			ir.SetVectorReg(static_cast<IR::VectorReg>(ds->luma_reg), ir.BitCastU32(odd_luma[p]));
			TranslateInstruction(half_rate->luma_store);
		}
	}

	// Append edge subtiles (one leader lane per 16-lane subtile) to RetraceBuffer for Pass 2.
	const auto subtile_lead = ir.IEqual(ir.BitwiseAnd(lane, HalfRateConst(15)), HalfRateConst(0));
	const auto do_append    = ir.LogicalAnd(in_range, ir.LogicalAnd(is_edge, subtile_lead));
	ir.SetExec(IR::U1(IR::Value(true)));
	ir.Emit(O::RetraceAppendU32, {ir.GetVectorReg(static_cast<IR::VectorReg>(H::kRegDsGuestWg)), do_append});
}

} // namespace Libs::Graphics::ShaderRecompiler::Frontend
