#include "graphics/shader/recompiler/ir/passes/ReadLaneElimination.h"

#include <algorithm>
#include <bit>
#include <optional>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::IR {
namespace {

struct ChainResult {
	Value value;
	Inst* write = nullptr;
};

ChainResult SearchChain(Value value, uint32_t lane, uint32_t wave_size) {
	for (;;) {
		value      = value.Resolve();
		auto* inst = value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::WriteLane) {
			return {value};
		}
		const auto selector = inst->Arg(2).Resolve();
		if (!selector.IsImmediate() || selector.GetType() != Type::U32) {
			return {value};
		}
		if (selector.U32() % wave_size == lane) {
			return {value, inst};
		}
		value = inst->Arg(0);
	}
}

bool IsPossibleToEliminate(Value source, uint32_t lane, uint32_t wave_size) {
	std::queue<Value>         queue;
	std::unordered_set<Inst*> visited;
	queue.push(source);

	while (!queue.empty()) {
		const auto chain = SearchChain(queue.front(), lane, wave_size);
		queue.pop();
		if (chain.write != nullptr) {
			continue;
		}
		auto* inst = chain.value.TryInstruction();
		if (inst == nullptr || inst->GetOpcode() != ValueOpcode::Phi || inst->NumArgs() == 0) {
			return false;
		}
		if (!visited.insert(inst).second) {
			continue;
		}
		for (size_t index = inst->NumArgs(); index-- > 0;) {
			queue.push(inst->Arg(index));
		}
	}
	return true;
}

using PhiMap = std::unordered_map<Inst*, Inst*>;

Value GetRealValue(PhiMap& phi_map, Value source, uint32_t lane, uint32_t wave_size) {
	const auto chain = SearchChain(source, lane, wave_size);
	if (chain.write != nullptr) {
		return chain.write->Arg(1);
	}

	auto* inst = chain.value.ResolveInstruction();
	EXIT_IF(inst->GetOpcode() != ValueOpcode::Phi);
	const auto [entry, is_new] = phi_map.try_emplace(inst);
	if (!is_new) {
		return Value(entry->second);
	}

	auto* block           = inst->Parent();
	auto  insertion_point = std::find_if(block->begin(), block->end(),
	                                     [&](const Inst& candidate) { return &candidate == inst; });
	EXIT_IF(insertion_point == block->end());
	auto& phi = *block->PrependNewInst(insertion_point, ValueOpcode::Phi);
	phi.SetFlags(Type::U32);
	entry->second = &phi;

	std::vector<Value> arguments;
	arguments.reserve(inst->NumArgs());
	for (size_t index = 0; index < inst->NumArgs(); index++) {
		arguments.push_back(GetRealValue(phi_map, inst->Arg(index), lane, wave_size));
	}
	const auto first = arguments.front().Resolve();
	if (std::ranges::all_of(arguments,
	                        [&](Value argument) { return argument.Resolve() == first; })) {
		phi.ReplaceUsesWith(first);
	} else {
		for (size_t index = 0; index < arguments.size(); index++) {
			phi.AddPhiOperand(inst->PhiBlock(index), arguments[index]);
		}
	}
	return Value(&phi);
}

struct ReductionSpec {
	ValueOpcode source_op;
	ValueOpcode target_op;
	uint32_t    neutral_bits;
	bool        is_float;
};

std::optional<ReductionSpec> FindReductionSpec(ValueOpcode op, bool allow_float) {
	switch (op) {
		case ValueOpcode::UMin32:
			return ReductionSpec {op, ValueOpcode::SubgroupUMinU32, UINT32_MAX, false};
		case ValueOpcode::UMax32:
			return ReductionSpec {op, ValueOpcode::SubgroupUMaxU32, 0u, false};
		case ValueOpcode::SMin32:
			return ReductionSpec {op, ValueOpcode::SubgroupSMinU32, 0x7fffffffu, false};
		case ValueOpcode::SMax32:
			return ReductionSpec {op, ValueOpcode::SubgroupSMaxU32, 0x80000000u, false};
		case ValueOpcode::IAdd32:
			return ReductionSpec {op, ValueOpcode::SubgroupIAddU32, 0u, false};
		case ValueOpcode::BitwiseOr32:
			return ReductionSpec {op, ValueOpcode::SubgroupBitwiseOrU32, 0u, false};
		case ValueOpcode::BitwiseAnd32:
			return ReductionSpec {op, ValueOpcode::SubgroupBitwiseAndU32, UINT32_MAX, false};
		case ValueOpcode::FPMin32:
			if (!allow_float) return std::nullopt;
			return ReductionSpec {op, ValueOpcode::SubgroupFMinF32, 0x7f800000u, true};
		case ValueOpcode::FPMax32:
			if (!allow_float) return std::nullopt;
			return ReductionSpec {op, ValueOpcode::SubgroupFMaxF32, 0xff800000u, true};
		default: return std::nullopt;
	}
}

// A full-EXEC prefix scan with both half-wave endpoint reads is a reduction.
// Fragment subgroups may have no physical invocation at either endpoint.
class WaveReductionMatcher {
public:
	WaveReductionMatcher(Block* block, ReductionSpec spec): block(block), spec(spec) {}

	Value Match(const Inst& outer) {
		const auto* low  = Get(UnwrapArgToU32(outer.Arg(0)), ValueOpcode::ReadLane);
		const auto* high = Get(UnwrapArgToU32(outer.Arg(1)), ValueOpcode::ReadLane);
		if (low == nullptr || high == nullptr || low->Arg(0).Resolve() != high->Arg(0).Resolve()) {
			return {};
		}
		const auto lane = [](Value value, uint32_t expected) {
			value = value.Resolve();
			return value.IsImmediate() && value.GetType() == Type::U32 &&
			       value.U32() % 64u == expected;
		};
		if (!((lane(low->Arg(1), 31) && lane(high->Arg(1), 63)) ||
		      (lane(low->Arg(1), 63) && lane(high->Arg(1), 31)))) {
			return {};
		}
		const auto* joined = UnwrapOpU32(Unwrap(low->Arg(0)));
		if (joined == nullptr) return {};
		for (size_t index = 0; index < 2; index++) {
			auto        attempt = *this;
			const auto  cross_v = attempt.UnwrapArgToU32(joined->Arg(index));
			const auto* cross   = attempt.Get(attempt.Unwrap(cross_v), ValueOpcode::Permlane16U32);
			if (cross == nullptr) continue;
			const auto flags  = cross->Flags<PermlaneFlags>();
			auto       prefix = attempt.Unwrap(attempt.UnwrapArgToU32(joined->Arg(1 - index)));
			if (prefix.IsEmpty()) continue;
			if (!flags.x16 || flags.fetch_inactive || !flags.bound_control ||
			    cross->Arg(1).Resolve() != Value(UINT32_MAX) ||
			    cross->Arg(2).Resolve() != Value(UINT32_MAX) ||
			    !attempt.FullExec(cross->Arg(3)) || attempt.Unwrap(cross->Arg(0)) != prefix) {
				continue;
			}
			for (const uint32_t shift: {8u, 4u, 2u, 1u}) {
				prefix = attempt.MatchRow(prefix, shift);
				if (prefix.IsEmpty()) break;
			}
			if (prefix.IsEmpty()) continue;
			prefix = attempt.Unwrap(prefix);
			if (prefix.IsEmpty()) continue;
			if (attempt.saved_exec.IsEmpty()) return prefix;
			if (attempt.MatchesNeutralSeed(prefix)) {
				return prefix;
			}
		}
		return {};
	}

private:
	Inst* Get(Value value, ValueOpcode opcode) const {
		if (value.IsEmpty()) return nullptr;
		auto* inst = value.Resolve().TryInstruction();
		return inst != nullptr && inst->Parent() == block && inst->GetOpcode() == opcode
		           ? inst : nullptr;
	}

	Value UnwrapArgToU32(Value value) const {
		value = value.Resolve();
		if (!spec.is_float) return value;
		const auto* bc = Get(value, ValueOpcode::BitCastF32U32);
		return bc != nullptr ? bc->Arg(0).Resolve() : Value {};
	}

	Inst* UnwrapOpU32(Value value) const {
		if (!spec.is_float) return Get(value, spec.source_op);
		const auto* bc = Get(value, ValueOpcode::BitCastU32F32);
		return bc != nullptr ? Get(bc->Arg(0), spec.source_op) : nullptr;
	}

	bool MatchesArgWithU32(Value op_arg, Value expected_u32) {
		op_arg       = op_arg.Resolve();
		expected_u32 = expected_u32.Resolve();
		if (!spec.is_float) {
			return Unwrap(op_arg) == expected_u32;
		}
		if (const auto* bc = Get(op_arg, ValueOpcode::BitCastF32U32)) {
			return Unwrap(bc->Arg(0)) == expected_u32;
		}
		if (auto* u_inst = expected_u32.TryInstruction();
		    u_inst != nullptr && u_inst->GetOpcode() == ValueOpcode::BitCastU32F32) {
			return u_inst->Arg(0).Resolve() == op_arg;
		}
		if (op_arg.IsImmediate() && op_arg.GetType() == Type::F32 &&
		    expected_u32.IsImmediate() && expected_u32.GetType() == Type::U32) {
			return std::bit_cast<uint32_t>(op_arg.F32Value()) == expected_u32.U32();
		}
		return false;
	}

	bool MatchesSavedExecSubset(Value predicate) const {
		predicate = predicate.Resolve();
		const auto matches_witness = [&](Value candidate) {
			return candidate == saved_exec ||
			       (!saved_exec_neg.IsEmpty() && candidate == saved_exec_neg);
		};
		if (matches_witness(predicate)) return true;
		const auto* subset = Get(predicate, ValueOpcode::LogicalAnd);
		return subset != nullptr && (matches_witness(subset->Arg(0).Resolve()) ||
		                             matches_witness(subset->Arg(1).Resolve()));
	}

	bool MatchesNeutralSeed(Value prefix) const {
		if (const auto* seed = Get(prefix, ValueOpcode::SelectU32);
		    seed != nullptr && seed->Arg(2).Resolve() == Value(spec.neutral_bits)) {
			return MatchesSavedExecSubset(seed->Arg(0));
		}
		if (spec.is_float) {
			if (const auto* bc = Get(prefix, ValueOpcode::BitCastU32F32)) {
				if (const auto* seed = Get(bc->Arg(0), ValueOpcode::SelectF32)) {
					const auto neutral = seed->Arg(2).Resolve();
					if (neutral.IsImmediate() && neutral.GetType() == Type::F32 &&
					    std::bit_cast<uint32_t>(neutral.F32Value()) == spec.neutral_bits) {
						return MatchesSavedExecSubset(seed->Arg(0));
					}
				}
			}
		}
		return false;
	}

	bool FullExec(Value predicate) {
		predicate = predicate.Resolve();
		if (predicate == Value(true)) return true;
		const auto* either = Get(predicate, ValueOpcode::LogicalOr);
		if (either == nullptr) return false;
		for (size_t index = 0; index < 2; index++) {
			const auto* negate = either->Arg(index).Resolve().TryInstruction();
			if (negate == nullptr || negate->GetOpcode() != ValueOpcode::LogicalNot ||
			    negate->Arg(0).Resolve() != either->Arg(1 - index).Resolve()) {
				continue;
			}
			const auto original = negate->Arg(0).Resolve();
			const auto inverted = either->Arg(index).Resolve();
			if (saved_exec.IsEmpty()) {
				saved_exec     = original;
				saved_exec_neg = inverted;
			}
			return saved_exec == original;
		}
		return false;
	}

	Value Unwrap(Value value) {
		while (const auto* select = Get(value, ValueOpcode::SelectU32)) {
			if (!FullExec(select->Arg(0))) break;
			value = select->Arg(1);
		}
		return value.Resolve();
	}

	static bool IsRowShift(const Inst& inst, uint32_t shift) {
		const auto flags = inst.Flags<DppMoveFlags>();
		return flags.control == 0x110u + shift && flags.row_mask == 0xf &&
		       flags.bank_mask == 0xf && !flags.fetch_inactive && !flags.bound_control && !flags.dpp8;
	}

	Value MatchRow(Value value, uint32_t shift) {
		const auto* update = Get(Unwrap(value), ValueOpcode::DppUpdateU32);
		if (update == nullptr || !IsRowShift(*update, shift) || !FullExec(update->Arg(2))) return {};
		const auto* combined = UnwrapOpU32(update->Arg(0));
		if (combined == nullptr) return {};
		const auto previous = Unwrap(update->Arg(1));
		for (size_t index = 0; index < 2; index++) {
			const auto* move = Get(UnwrapArgToU32(combined->Arg(index)), ValueOpcode::DppMoveU32);
			if (move == nullptr || !IsRowShift(*move, shift) || !FullExec(move->Arg(1))) continue;
			if (Unwrap(move->Arg(0)) == previous &&
			    MatchesArgWithU32(combined->Arg(1 - index), previous)) {
				return previous;
			}
		}
		return {};
	}

	Block*        block;
	ReductionSpec spec;
	Value         saved_exec;
	Value         saved_exec_neg;
};

} // namespace

ReadLaneStats EliminateReadLane(Program& program, uint32_t wave_size, bool reductions,
                                bool float_reductions) {
	ReadLaneStats stats;
	if (wave_size != 32u && wave_size != 64u) {
		return stats;
	}

	for (auto* block: program.blocks) {
		for (auto& inst: *block) {
			if (reductions && wave_size == 64u) {
				if (const auto spec = FindReductionSpec(inst.GetOpcode(), float_reductions)) {
					const auto seed = WaveReductionMatcher(block, *spec).Match(inst);
					if (!seed.IsEmpty()) {
						const auto position = std::find_if(block->begin(), block->end(),
						                                   [&](const Inst& candidate) { return &candidate == &inst; });
						Value input = seed;
						if (spec->is_float) {
							auto* seed_inst = seed.Resolve().TryInstruction();
							if (seed_inst != nullptr && seed_inst->GetOpcode() == ValueOpcode::BitCastU32F32) {
								input = seed_inst->Arg(0).Resolve();
							} else {
								input = Value(&*block->PrependNewInst(position, ValueOpcode::BitCastF32U32, {seed}));
							}
						}
						auto& reduction = *block->PrependNewInst(position, spec->target_op, {input});
						inst.ReplaceUsesWith(Value(&reduction));
						stats.rewritten_reductions++;
					}
					continue;
				}
			}
			if (inst.GetOpcode() != ValueOpcode::ReadLane) {
				continue;
			}
			const auto selector = inst.Arg(1).Resolve();
			if (!selector.IsImmediate() || selector.GetType() != Type::U32) {
				continue;
			}

			const auto lane  = selector.U32() % wave_size;
			const auto chain = SearchChain(inst.Arg(0), lane, wave_size);
			if (chain.write != nullptr) {
				inst.ReplaceUsesWith(chain.write->Arg(1));
				stats.rewritten_reads++;
				continue;
			}
			auto* producer = chain.value.TryInstruction();
			if (producer == nullptr || producer->GetOpcode() != ValueOpcode::Phi ||
			    !IsPossibleToEliminate(chain.value, lane, wave_size)) {
				continue;
			}

			PhiMap phi_map;
			inst.ReplaceUsesWith(GetRealValue(phi_map, chain.value, lane, wave_size));
			stats.rewritten_reads++;
		}
	}
	return stats;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
