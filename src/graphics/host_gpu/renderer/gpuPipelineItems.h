#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUPIPELINEITEMS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUPIPELINEITEMS_H_

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/gpuPipeline.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/walkFan.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/shader.h"
#include "kernel/addressFold.h"

#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

// KYTY_GPU_PIPELINE work items (gpuPipeline.h): what the front computes for one draw or dispatch
// and the record thread consumes.
namespace Libs::Graphics::GpuPipeline {

// Intrusive refcounted pooled block for trivially-copyable register snapshots (HW::Context,
// HW::UserConfig, HW::Shader): eliminates per-change make_shared/ifree heap churn between Front
// and Back threads while keeping identical shared const-block lifetime semantics.
template <typename Block>
class SharedBlockPool;

template <typename Block>
struct PooledBlockNode {
	std::atomic<uint32_t> refs {1};
	Block                 value;
};

template <typename Block>
class PooledBlockPtr {
public:
	PooledBlockPtr() noexcept = default;
	PooledBlockPtr(std::nullptr_t) noexcept {}
	explicit PooledBlockPtr(PooledBlockNode<Block>* node) noexcept : m_node(node) {}

	PooledBlockPtr(const PooledBlockPtr& other) noexcept : m_node(other.m_node) {
		if (m_node != nullptr) {
			m_node->refs.fetch_add(1u, std::memory_order_relaxed);
		}
	}
	PooledBlockPtr(PooledBlockPtr&& other) noexcept : m_node(other.m_node) {
		other.m_node = nullptr;
	}
	PooledBlockPtr& operator=(const PooledBlockPtr& other) noexcept {
		if (this != &other) {
			reset();
			m_node = other.m_node;
			if (m_node != nullptr) {
				m_node->refs.fetch_add(1u, std::memory_order_relaxed);
			}
		}
		return *this;
	}
	PooledBlockPtr& operator=(PooledBlockPtr&& other) noexcept {
		if (this != &other) {
			reset();
			m_node       = other.m_node;
			other.m_node = nullptr;
		}
		return *this;
	}
	~PooledBlockPtr() { reset(); }

	void reset() noexcept {
		if (m_node != nullptr) {
			auto* node = m_node;
			m_node     = nullptr;
			if (node->refs.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
				SharedBlockPool<Block>::Instance().Release(node);
			}
		}
	}

	[[nodiscard]] const Block* get() const noexcept { return m_node ? &m_node->value : nullptr; }
	[[nodiscard]] explicit operator bool() const noexcept { return m_node != nullptr; }
	[[nodiscard]] bool operator==(std::nullptr_t) const noexcept { return m_node == nullptr; }
	[[nodiscard]] bool operator!=(std::nullptr_t) const noexcept { return m_node != nullptr; }

private:
	PooledBlockNode<Block>* m_node = nullptr;
};

template <typename Block>
class SharedBlockPool {
public:
	static SharedBlockPool& Instance() noexcept {
		static SharedBlockPool pool;
		return pool;
	}

	PooledBlockPtr<Block> Acquire(const Block& src) {
		PooledBlockNode<Block>* node = nullptr;
		{
			std::lock_guard lock(m_mutex);
			if (!m_free.empty()) {
				node = m_free.back();
				m_free.pop_back();
			}
		}
		if (node == nullptr) {
			node = new PooledBlockNode<Block>();
		} else {
			node->refs.store(1u, std::memory_order_relaxed);
		}
		std::memcpy(&node->value, &src, sizeof(Block));
		return PooledBlockPtr<Block>(node);
	}

	void Release(PooledBlockNode<Block>* node) noexcept {
		if (node == nullptr) return;
		std::lock_guard lock(m_mutex);
		if (m_free.size() < kMaxPooled) {
			m_free.push_back(node);
			return;
		}
		delete node;
	}

private:
	static constexpr size_t              kMaxPooled = 128;
	std::mutex                           m_mutex;
	std::vector<PooledBlockNode<Block>*> m_free;
};

// The register blocks of one queued item (CommandBuffer's accessors return them while the item's
// job runs, RegisterSnapshotScope). Blocks are shared between consecutive items until the CP
// changes them (RegisterSnapshotCache): about 670 items/frame, but far fewer register changes.
// The record path only reads them (it gets mutable references through CommandBuffer: a write
// there would change every item sharing the block).
struct RegisterSnapshot {
	PooledBlockPtr<HW::Context>    context;
	PooledBlockPtr<HW::UserConfig> user_config;
	PooledBlockPtr<HW::Shader>     shaders;
	uint64_t                       ctx_id = 0;
};
static_assert(std::is_trivially_copyable_v<HW::Context> &&
              std::is_trivially_copyable_v<HW::UserConfig> &&
              std::is_trivially_copyable_v<HW::Shader>);

// The front's last snapshot blocks: a new item reuses a block whose bytes equal the live block
// (copy on change instead of a copy per item). Front only.
class RegisterSnapshotCache {
public:
	RegisterSnapshot Take(const CommandBuffer& buffer, uint64_t ctx_gen = 0, uint64_t ucfg_gen = 0,
	                      uint64_t sh_gen = 0) {
		const auto prev_ctx = m_last.context.get();
		auto ctx = Reuse(m_last.context, m_last_ctx_ptr, m_last_ctx_gen, buffer.LiveRegisters(), ctx_gen);
		if (ctx.get() != prev_ctx) ++m_ctx_id;
		return {std::move(ctx),
		        Reuse(m_last.user_config, m_last_ucfg_ptr, m_last_ucfg_gen, buffer.LiveUserConfig(), ucfg_gen),
		        Reuse(m_last.shaders, m_last_sh_ptr, m_last_sh_gen, buffer.LiveShaders(), sh_gen),
		        m_ctx_id};
	}
	[[nodiscard]] uint64_t Copies() const { return m_copies; }

private:
	template <typename Block>
	PooledBlockPtr<Block> Reuse(PooledBlockPtr<Block>& last, const Block*& last_ptr,
	                            uint64_t& last_gen, const Block& live, uint64_t gen) {
		if (gen != 0 && last != nullptr && last_ptr == &live && last_gen == gen) {
			return last;
		}
		if (last == nullptr || std::memcmp(last.get(), &live, sizeof(Block)) != 0) {
			last = SharedBlockPool<Block>::Instance().Acquire(live);
			m_copies++;
		}
		last_ptr = &live;
		last_gen = gen;
		return last;
	}
	struct {
		PooledBlockPtr<HW::Context>    context;
		PooledBlockPtr<HW::UserConfig> user_config;
		PooledBlockPtr<HW::Shader>     shaders;
	} m_last;
	const HW::Context*    m_last_ctx_ptr  = nullptr;
	const HW::UserConfig* m_last_ucfg_ptr = nullptr;
	const HW::Shader*     m_last_sh_ptr   = nullptr;
	uint64_t              m_last_ctx_gen  = 0;
	uint64_t              m_last_ucfg_gen = 0;
	uint64_t              m_last_sh_gen   = 0;
	uint64_t              m_copies        = 0;
	uint64_t              m_ctx_id        = 0;
};

inline uint64_t g_back_ctx_id = 0;

class RegisterSnapshotScope {
public:
	explicit RegisterSnapshotScope(const RegisterSnapshot& snapshot)
	    : m_scope(g_back_register_override, {const_cast<HW::Context*>(snapshot.context.get()),
	                                         const_cast<HW::UserConfig*>(snapshot.user_config.get()),
	                                         const_cast<HW::Shader*>(snapshot.shaders.get())}),
	      m_prev_ctx_id(g_back_ctx_id) {
		g_back_ctx_id = snapshot.ctx_id;
	}
	~RegisterSnapshotScope() { g_back_ctx_id = m_prev_ctx_id; }

private:
	BasicOverrideScope<RegisterOverride> m_scope;
	uint64_t                             m_prev_ctx_id = 0;
};

// Materialized resources copied for the item: the program cache keeps one snapshot per source
// and the front's next materialization of the same source overwrites it (C2, round B4).
// Snapshots are recycled through a small pool so their nested vectors keep heap capacity
// across draws (zero malloc/free per draw).
class ResourceSnapshotPool {
public:
	static ResourceSnapshotPool& Instance() noexcept {
		static ResourceSnapshotPool pool;
		return pool;
	}

	std::unique_ptr<ShaderRecompiler::IR::ResourceSnapshot> Acquire(
	    const ShaderRecompiler::IR::ResourceSnapshot& src) {
		std::unique_ptr<ShaderRecompiler::IR::ResourceSnapshot> dst;
		{
			std::lock_guard lock(m_mutex);
			if (!m_free.empty()) {
				dst = std::move(m_free.back());
				m_free.pop_back();
			}
		}
		if (dst == nullptr) {
			return std::make_unique<ShaderRecompiler::IR::ResourceSnapshot>(src);
		}
		*dst = src;
		return dst;
	}

	void Release(std::unique_ptr<ShaderRecompiler::IR::ResourceSnapshot>&& snap) noexcept {
		if (snap == nullptr) return;
		snap->native_srt.reset();
		snap->deferred_native_words.clear();
		std::lock_guard lock(m_mutex);
		if (m_free.size() < kMaxPooled) {
			m_free.push_back(std::move(snap));
		}
	}

private:
	static constexpr size_t kMaxPooled = 256;
	std::mutex m_mutex;
	std::vector<std::unique_ptr<ShaderRecompiler::IR::ResourceSnapshot>> m_free;
};

class ResourceCopies {
public:
	ResourceCopies()                                 = default;
	ResourceCopies(const ResourceCopies&)            = delete;
	ResourceCopies& operator=(const ResourceCopies&) = delete;
	ResourceCopies(ResourceCopies&&) noexcept        = default;
	ResourceCopies& operator=(ResourceCopies&&) noexcept = default;
	~ResourceCopies() {
		ReleaseAll();
	}

	void ReleaseAll() noexcept {
		if (!m_copies.empty()) {
			auto& pool = ResourceSnapshotPool::Instance();
			for (auto& snap: m_copies) {
				pool.Release(std::move(snap));
			}
			m_copies.clear();
		}
		m_shared_refs.clear();
	}

	// Repoints `stage` at a private recycled copy of its resources, or keeps an immutable
	// shared_ptr from ResourceMemo with zero memcpy and zero pool mutex contention.
	void Own(ShaderStageRuntime& stage) {
		if (stage.resources == nullptr) {
			return;
		}
		if (auto shared = FindFrontSharedSnapshot(stage.resources)) {
			m_shared_refs.push_back(std::move(shared));
			return;
		}
		m_copies.push_back(ResourceSnapshotPool::Instance().Acquire(*stage.resources));
		stage.resources = m_copies.back().get();
	}

private:
	std::vector<std::unique_ptr<ShaderRecompiler::IR::ResourceSnapshot>> m_copies;
	std::vector<std::shared_ptr<const void>>                             m_shared_refs;
};

inline void CollectStagePendingWrites(const ShaderStageRuntime& stage, PendingWriteTicket& ticket) noexcept {
	if (stage.program == nullptr) return;
	const auto& info = stage.program->info;
	if (info.bda_writes || stage.program->has_address_writes || info.uses_gds) {
		ticket.AddUnbounded();
		return;
	}
	bool has_written_buf = false;
	for (const auto& b: info.buffers) {
		if (b.written) {
			has_written_buf = true;
			break;
		}
	}
	if (!has_written_buf) return;
	if (stage.resources == nullptr) {
		ticket.AddUnbounded();
		return;
	}
	const auto& bufs = stage.resources->buffers;
	for (size_t i = 0; i < info.buffers.size(); ++i) {
		if (!info.buffers[i].written) continue;
		if (i >= bufs.size() || bufs[i].dword_count < 4u) {
			ticket.AddUnbounded();
			return;
		}
		const auto&    meta       = info.buffers[i];
		const auto&    w          = bufs[i].dwords;
		const uint64_t base48     = uint64_t {w[0]} | (uint64_t {w[1] & 0xffffu} << 32u);
		const uint32_t stride     = (w[1] >> 16u) & 0x3fffu;
		const uint32_t num_records = w[2];
		const uint32_t oob_select = (w[3] >> 28u) & 0x3u;
		if (base48 == 0u || num_records == 0u) continue;
		uint64_t bytes = (stride == 0u) ? uint64_t {num_records}
		                                : uint64_t {stride} * uint64_t {num_records};
		if (stride == 0u && oob_select == 2u && !meta.scalar) {
			if (meta.max_byte_extent == 0u) {
				ticket.AddUnbounded();
				return;
			}
			bytes = std::max(bytes, uint64_t {meta.max_byte_extent});
		}
		uint64_t folded = 0;
		if (!Kernel::AddressFold::FoldSpan(base48, bytes, &folded)) {
			ticket.AddUnbounded();
			return;
		}
		ticket.AddRange(folded, bytes);
	}
}

// RefreshShaders' output for a draw, computed on the front.
struct PreparedDrawShaders {
	uint32_t                             color_output_mask = 0;
	bool                                 ps_active         = false;
	std::array<ShaderVertexInputInfo, 3> vertex_info;
	ShaderPixelInputInfo                 ps_input_info;
	PipelineCache::GraphicsPrograms      programs;
	ShaderIndirectDrawInfo               indirect;
	ResourceCopies                       copies;

	void OwnResources() {
		for (uint32_t i = 0; i < programs.VertexStageCount(); i++) copies.Own(vertex_info[i].stage);
		if (ps_active) copies.Own(ps_input_info.stage);
	}

	void CollectPendingWrites(PendingWriteTicket& ticket) const noexcept {
		for (uint32_t i = 0; i < programs.VertexStageCount(); i++) {
			CollectStagePendingWrites(vertex_info[i].stage, ticket);
		}
		if (ps_active) {
			CollectStagePendingWrites(ps_input_info.stage, ticket);
		}
	}

	[[nodiscard]] bool HasWrittenBuffer() const noexcept {
		auto stage_writes = [](const ShaderStageRuntime& s) noexcept {
			if (s.program == nullptr) return false;
			if (s.program->info.bda_writes || s.program->has_address_writes || s.program->info.uses_gds) {
				return true;
			}
			for (const auto& b: s.program->info.buffers) {
				if (b.written) return true;
			}
			return false;
		};
		for (uint32_t i = 0; i < programs.VertexStageCount(); i++) {
			if (stage_writes(vertex_info[i].stage)) return true;
		}
		return ps_active && stage_writes(ps_input_info.stage);
	}
};

// GetComputeProgram's output for a dispatch, computed on the front.
struct PreparedComputeProgram {
	ShaderProgram          program;
	ShaderComputeInputInfo input_info;
	ResourceCopies         copies;
	bool                   exact_small_producer = false;
	bool                   omitted_empty        = false;

	void CollectPendingWrites(PendingWriteTicket& ticket) const noexcept {
		CollectStagePendingWrites(input_info.stage, ticket);
	}
};

// A queued draw: its registers and, when it walks, the front's walk.
struct DrawItem {
	DrawItem() = default;
	explicit DrawItem(RegisterSnapshot snapshot): registers(std::move(snapshot)) {}
	RegisterSnapshot    registers;
	PreparedDrawShaders shaders;
	WalkFan::PrewalkList walks; // KYTY_GPU_FAN: the front's walk jobs, taken by the recorder
	bool                prepared = false;

	void Reset(RegisterSnapshot snapshot) noexcept {
		registers = std::move(snapshot);
		const uint32_t prev_stages = std::max<uint32_t>(1u, shaders.programs.VertexStageCount());
		for (uint32_t i = 0; i < prev_stages && i < 3u; ++i) {
			shaders.vertex_info[i].ResetActive();
		}
		shaders.color_output_mask = 0;
		shaders.ps_active         = false;
		shaders.ps_input_info     = {};
		shaders.programs          = {};
		shaders.indirect          = {};
		shaders.copies.ReleaseAll();
		walks.Clear();
		prepared = false;
	}
};

// A queued dispatch.
struct DispatchItem {
	DispatchItem() = default;
	explicit DispatchItem(RegisterSnapshot snapshot): registers(std::move(snapshot)) {}
	RegisterSnapshot       registers;
	PreparedComputeProgram compute;
	WalkFan::PrewalkList   walks;
	bool                   prepared = false;

	void Reset(RegisterSnapshot snapshot) noexcept {
		registers                    = std::move(snapshot);
		compute.program              = {};
		compute.input_info           = {};
		compute.copies.ReleaseAll();
		compute.exact_small_producer = false;
		compute.omitted_empty        = false;
		walks.Clear();
		prepared = false;
	}
};

// Recycled pool of DrawItem / DispatchItem avoiding per-draw heap alloc + 9 KB zero-init of
// ShaderVertexInputInfo[3], using a zero-overhead unique_ptr custom deleter (no shared_ptr control block).
template <typename Item>
class PipeItemPool;

template <typename Item>
struct PipeItemDeleter {
	void operator()(Item* ptr) const noexcept { PipeItemPool<Item>::Instance().Release(ptr); }
};

template <typename Item>
using PooledItemPtr = std::unique_ptr<Item, PipeItemDeleter<Item>>;

template <typename Item>
class PipeItemPool {
public:
	static PipeItemPool& Instance() noexcept {
		static PipeItemPool pool;
		return pool;
	}

	PooledItemPtr<Item> Acquire(RegisterSnapshot snapshot) {
		Item* raw = nullptr;
		{
			std::lock_guard lock(m_mutex);
			if (!m_free.empty()) {
				raw = m_free.back();
				m_free.pop_back();
			}
		}
		if (raw == nullptr) {
			raw = new Item(std::move(snapshot));
		} else {
			raw->Reset(std::move(snapshot));
		}
		return PooledItemPtr<Item>(raw);
	}

	void Release(Item* ptr) noexcept {
		if (ptr == nullptr) return;
		ptr->registers = {};
		if constexpr (std::is_same_v<Item, DrawItem>) {
			ptr->shaders.copies.ReleaseAll();
		} else {
			ptr->compute.copies.ReleaseAll();
		}
		ptr->walks.Clear();
		std::lock_guard lock(m_mutex);
		if (m_free.size() < kMaxPooled) {
			m_free.push_back(ptr);
			return;
		}
		delete ptr;
	}

private:
	static constexpr size_t kMaxPooled = 128;

	std::mutex         m_mutex;
	std::vector<Item*> m_free;
};

// Set on the single record thread while a job whose item the front prepared runs; RefreshShaders
// and the dispatch path take their result from here instead of walking the SRT. Plain globals
// gated by OnBack() avoid dynamic TLSDESC overhead on Android arm64.
inline PreparedDrawShaders*    g_back_prepared_draw    = nullptr;
inline PreparedComputeProgram* g_back_prepared_compute = nullptr;

[[nodiscard]] inline PreparedDrawShaders* CurrentPreparedDraw() noexcept {
	return OnBack() ? g_back_prepared_draw : nullptr;
}
[[nodiscard]] inline PreparedComputeProgram* CurrentPreparedCompute() noexcept {
	return OnBack() ? g_back_prepared_compute : nullptr;
}

} // namespace Libs::Graphics::GpuPipeline

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUPIPELINEITEMS_H_
