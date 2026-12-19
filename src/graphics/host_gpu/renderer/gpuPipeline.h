#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUPIPELINE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUPIPELINE_H_

#include "common/uniqueFunction.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <stop_token>
#include <thread>

// Two-stage GPU thread (KYTY_GPU_PIPELINE, research/gputhread_pipeline.md). The GPU thread (the
// "front") keeps parsing PM4 and runs the SRT walk / materialize / program lookup of a draw or
// dispatch; the bind + record part of that item runs as a job on a record thread (the "back"),
// in submission order, while the front prepares the next item. Everything else the front does
// that touches renderer state (caches, the command scheduler, Vulkan, guest-memory readbacks)
// first drains the back stage, so renderer state keeps a single owner at any time:
//   - the back thread while it runs jobs,
//   - the front thread once the queue is drained.
// The back thread is a GPU thread for GuestGpu::IsGpuThread() (faults it takes are handled
// inline, as on the front).
namespace Libs::Graphics::GpuPipeline {

// KYTY_GPU_PIPELINE=1 (default 0); with KYTY_LIVE_KNOBS=1 the live key gpu_pipe=0/1 overrides it.
// Read by the front at item boundaries.
[[nodiscard]] bool Enabled();

// KYTY_PIPE_BATCH=1 (default 0); with KYTY_LIVE_KNOBS=1 the live key pipe_batch=0/1 overrides it.
// Batched handoff: the record thread takes every queued job at once and the two threads only wake
// each other when the other one sleeps (a full queue, a drain, an idle record thread), instead of
// three condition-variable broadcasts per job (a futex syscall each on bionic). Read by the record
// thread before each batch.
[[nodiscard]] bool BatchEnabled();

// The record thread's job queue. Jobs run in order; Drain() returns once every job queued so far
// has finished. Bounded: Enqueue blocks while kMaxQueued jobs wait (with batched handoff: while
// kMaxQueued jobs are queued or taken but unfinished). With KYTY_PIPE_SPIN (pipeSpin.h) the three
// waits (drain, full queue, the idle record thread) spin briefly before they sleep.
class RecordThread {
public:
	static constexpr uint32_t kMaxQueued = 64;

	RecordThread();
	~RecordThread();
	RecordThread(const RecordThread&)            = delete;
	RecordThread& operator=(const RecordThread&) = delete;

	void Enqueue(Common::UniqueFunction<void>&& job);
	void Drain();
	[[nodiscard]] bool Idle() const;
	// Queued jobs and whether one is running (watchdog; any thread).
	[[nodiscard]] size_t Queued() const;
	[[nodiscard]] bool   Busy() const;

private:
	void Run(const std::stop_token& stop);
	static void* Entry(void* self);

	mutable std::mutex                       m_mutex;
	std::condition_variable                  m_work;
	std::condition_variable                  m_done;
	std::deque<Common::UniqueFunction<void>> m_jobs;
	bool                                     m_busy = false;
	// Batched handoff (BatchEnabled): the mode of the current batch, the jobs taken but not
	// finished, whether the record thread sleeps on m_work, and the front threads waiting on m_done.
	bool                                     m_batch         = false;
	uint32_t                                 m_running       = 0;
	bool                                     m_sleeping      = false;
	uint32_t                                 m_full_waiters  = 0;
	uint32_t                                 m_drain_waiters = 0;
	std::atomic<uint32_t>                    m_full_waiters_hint {0};
	// KYTY_PIPE_SPIN (pipeSpin.h): lock-free mirrors that the spinning waits poll. Written under
	// m_mutex, read without it: jobs queued or taken but unfinished (m_jobs.size() + m_running),
	// and jobs in m_jobs. A job's completion is released through m_outstanding.
	std::atomic<uint32_t>                    m_outstanding {0};
	std::atomic<uint32_t>                    m_queued {0};
	// The recorder re-walks SRTs (fallback, stolen fan-out jobs), which recurse deeply
	// (SrtWalker::EvaluateWide); bionic's default 1 MiB thread stack is not enough (walk workers:
	// d9b44d54). A pthread with kStackBytes (virtual; touched pages only).
	static constexpr size_t                  kStackBytes = 16u << 20u;
	std::stop_source                         m_stop;
	pthread_t                                m_thread {};
};

// Process-wide mirror of Instance().get() for zero-overhead inline checks when pipeline is unused.
inline std::atomic<RecordThread*> g_back_created {nullptr};
// Thread pointer (tpidr_el0 on ARM64) of the RecordThread while active, avoiding TLS dynamic lookup.
inline std::atomic<uintptr_t>     g_back_tp {0};
// Zero-contention Front-private FIFO ring for pending Back writes.
// Front is the sole producer & reader of g_pending_ring; Back executes jobs strictly in FIFO order
// and publishes completion via one release store to g_pending_done_seq (zero atomic RMWs, zero
// cross-core cache-line bouncing on disjoint clean Front reads).
inline std::atomic<uint64_t>      g_sync_src_write {0};
inline std::atomic<uint64_t>      g_sync_src_read {0};
inline std::atomic<uint64_t>      g_sync_src_unmap {0};
inline std::atomic<uint64_t>      g_cs_barriers_emitted {0};
inline std::atomic<uint64_t>      g_cs_barriers_skipped {0};

alignas(64) inline std::atomic<uint64_t> g_pending_done_seq {0};     // Written by Back only (release store)
alignas(64) inline std::atomic<uint64_t> g_pending_enqueued_seq {0}; // Written by Front only (release store)

struct PendingRangeEntry {
	uint64_t begin      = 0;
	uint64_t end        = 0;
	uint64_t ticket_seq = 0;
	uint64_t value      = 0;
	uint8_t  value_size = 0; // 4 or 8 for exact immediate write, else 0
	bool     unbounded  = false;
};
inline constexpr uint32_t kPendingRingSize = 512u; // power of 2
alignas(64) inline std::array<PendingRangeEntry, kPendingRingSize> g_pending_ring {};
inline uint64_t g_pending_next_seq        = 0; // Front-only monotonic ticket sequence
inline uint32_t g_pending_head            = 0; // Front-only FIFO head
inline uint32_t g_pending_tail            = 0; // Front-only FIFO tail
inline uint32_t g_pending_unbounded_count = 0; // Front-only count of unbounded entries in ring
inline uint64_t g_pending_overflow_seq    = 0; // Front-only: non-zero if ring overflowed

inline void RetirePendingWrites() noexcept {
	if (g_pending_head == g_pending_tail && g_pending_overflow_seq == 0u) return;
	const uint64_t done = g_pending_done_seq.load(std::memory_order_acquire);
	while (g_pending_head != g_pending_tail) {
		const auto& e = g_pending_ring[g_pending_head & (kPendingRingSize - 1u)];
		if (e.ticket_seq > done) break;
		if (e.unbounded) --g_pending_unbounded_count;
		++g_pending_head;
	}
	if (g_pending_overflow_seq != 0u && done >= g_pending_overflow_seq) {
		g_pending_overflow_seq = 0u;
	}
}

[[nodiscard]] inline bool HasPendingComputeWrites() noexcept {
	const uint64_t enq = g_pending_enqueued_seq.load(std::memory_order_acquire);
	return g_pending_done_seq.load(std::memory_order_acquire) < enq;
}

[[nodiscard]] inline bool HasPendingUnboundedWrites() noexcept {
	RetirePendingWrites();
	return g_pending_unbounded_count != 0u || g_pending_overflow_seq != 0u;
}

enum class PendingWriteQuery : uint8_t {
	None,       // no queued Back write overlaps [addr, addr + size)
	ExactValue, // latest overlapping queued write is an exact immediate write of this range
	Unknown,    // unbounded or non-immediate/partial write overlaps
};

struct PendingWriteTicket {
	uint64_t seq = 0;

	[[nodiscard]] bool Active() const noexcept { return seq != 0u; }

	void EnsureSeq() noexcept {
		if (seq == 0u) {
			seq = ++g_pending_next_seq;
			g_pending_enqueued_seq.store(seq, std::memory_order_release);
		}
	}

	void PushEntry(const PendingRangeEntry& entry) noexcept {
		if (g_pending_tail - g_pending_head >= kPendingRingSize) {
			RetirePendingWrites();
			if (g_pending_tail - g_pending_head >= kPendingRingSize) {
				g_pending_overflow_seq = entry.ticket_seq;
				return;
			}
		}
		g_pending_ring[g_pending_tail & (kPendingRingSize - 1u)] = entry;
		++g_pending_tail;
		if (entry.unbounded) ++g_pending_unbounded_count;
	}

	void AddUnbounded() noexcept {
		EnsureSeq();
		PushEntry({0u, 0u, seq, 0u, 0u, true});
	}

	void AddRangeImpl(uint64_t begin, uint64_t size, uint64_t value, uint8_t value_size) noexcept {
		if (size == 0u || begin > UINT64_MAX - size) {
			AddUnbounded();
			return;
		}
		EnsureSeq();
		PushEntry({begin, begin + size, seq, value, value_size, false});
	}

	void AddRange(uint64_t begin, uint64_t size) noexcept { AddRangeImpl(begin, size, 0u, 0u); }

	void AddImmediateRange(uint64_t begin, uint64_t size, uint64_t value) noexcept {
		AddRangeImpl(begin, size, value, (size == 4u || size == 8u) ? static_cast<uint8_t>(size) : uint8_t {0u});
	}

	void Release() noexcept {
		if (seq == 0u) return;
		const uint64_t s = seq;
		seq = 0u;
		if (s > g_pending_done_seq.load(std::memory_order_relaxed)) {
			g_pending_done_seq.store(s, std::memory_order_release);
		}
	}
};

// Front-only query: checks queued Back writes overlapping [addr, addr + size) and returns the
// exact value of the latest overlapping immediate write when safe.
[[nodiscard]] inline PendingWriteQuery QueryPendingWrite(uint64_t addr, uint64_t size,
                                                         uint64_t& out_value,
                                                         uint64_t* dbg_begin = nullptr,
                                                         uint64_t* dbg_end   = nullptr,
                                                         uint8_t*  dbg_vsize = nullptr) noexcept {
	if (__builtin_expect(g_pending_head == g_pending_tail && g_pending_overflow_seq == 0u, 1)) {
		return PendingWriteQuery::None;
	}
	RetirePendingWrites();
	if (g_pending_overflow_seq != 0u || g_pending_unbounded_count != 0u) {
		return PendingWriteQuery::Unknown;
	}
	if (g_pending_head == g_pending_tail) {
		return PendingWriteQuery::None;
	}
	const uint64_t end = (size != 0u && addr <= UINT64_MAX - size) ? (addr + size) : UINT64_MAX;
	for (uint32_t i = g_pending_tail; i != g_pending_head;) {
		--i;
		const auto& e = g_pending_ring[i & (kPendingRingSize - 1u)];
		if (addr < e.end && e.begin < end) {
			if (e.value_size == size && e.begin == addr) {
				out_value = e.value;
				return PendingWriteQuery::ExactValue;
			}
			if (e.value_size == 8u && size == 4u && (addr == e.begin || addr == e.begin + 4u)) {
				out_value = (addr == e.begin) ? static_cast<uint32_t>(e.value)
				                              : static_cast<uint32_t>(e.value >> 32u);
				return PendingWriteQuery::ExactValue;
			}
			if (dbg_begin) *dbg_begin = e.begin;
			if (dbg_end) *dbg_end = e.end;
			if (dbg_vsize) *dbg_vsize = e.value_size;
			return PendingWriteQuery::Unknown;
		}
	}
	return PendingWriteQuery::None;
}

// Front-only check: true iff any queued Back job has an explicit ranged write overlapping [addr, addr + size).
[[nodiscard]] inline bool MayHavePendingRangedWrite(uint64_t addr, uint64_t size) noexcept {
	if (__builtin_expect(g_pending_head == g_pending_tail && g_pending_overflow_seq == 0u, 1)) {
		return false;
	}
	if (__builtin_expect(g_pending_overflow_seq != 0u, 0)) {
		RetirePendingWrites();
		if (g_pending_overflow_seq != 0u) return true;
		if (g_pending_head == g_pending_tail) return false;
	}
	const uint64_t end = (size != 0u && addr <= UINT64_MAX - size) ? (addr + size) : UINT64_MAX;
	bool hit = false;
	for (uint32_t i = g_pending_head; i != g_pending_tail; ++i) {
		const auto& e = g_pending_ring[i & (kPendingRingSize - 1u)];
		if (!e.unbounded && addr < e.end && e.begin < end) {
			hit = true;
			break;
		}
	}
	if (!hit) return false;
	RetirePendingWrites();
	for (uint32_t i = g_pending_head; i != g_pending_tail; ++i) {
		const auto& e = g_pending_ring[i & (kPendingRingSize - 1u)];
		if (!e.unbounded && addr < e.end && e.begin < end) return true;
	}
	return false;
}

// Front-only check: true iff any queued Back job may write [addr, addr + size).
// Zero atomic loads or cross-core cache-line traffic when disjoint from active ring entries.
[[nodiscard]] inline bool MayHavePendingWrite(uint64_t addr, uint64_t size) noexcept {
	if (__builtin_expect(g_pending_head == g_pending_tail && g_pending_overflow_seq == 0u, 1)) {
		return false;
	}
	const uint64_t end = (size != 0u && addr <= UINT64_MAX - size) ? (addr + size) : UINT64_MAX;
	if (__builtin_expect(g_pending_unbounded_count == 0u && g_pending_overflow_seq == 0u, 1)) {
		bool hit = false;
		for (uint32_t i = g_pending_head; i != g_pending_tail; ++i) {
			const auto& e = g_pending_ring[i & (kPendingRingSize - 1u)];
			if (addr < e.end && e.begin < end) {
				hit = true;
				break;
			}
		}
		if (!hit) return false;
	}
	RetirePendingWrites();
	if (g_pending_overflow_seq != 0u || g_pending_unbounded_count != 0u) {
		return true;
	}
	for (uint32_t i = g_pending_head; i != g_pending_tail; ++i) {
		const auto& e = g_pending_ring[i & (kPendingRingSize - 1u)];
		if (addr < e.end && e.begin < end) return true;
	}
	return false;
}

#if defined(__aarch64__)
[[nodiscard]] inline uintptr_t CurrentThreadPointer() noexcept {
	uintptr_t tp = 0;
	asm volatile("mrs %0, tpidr_el0" : "=r"(tp));
	return tp;
}
#endif

// Front-only 8-entry ring keeping immutable ResourceMemo snapshots alive across
// PipelineCache -> ResourceCopies::Own without enlarging trivially-copyable ShaderStageRuntime.
inline std::array<std::shared_ptr<const void>, 8> g_front_shared_snaps {};
inline uint32_t                                   g_front_shared_snap_cursor = 0;

inline void NoteFrontSharedSnapshot(const std::shared_ptr<const void>& sp) noexcept {
	if (!sp) return;
	for (const auto& existing: g_front_shared_snaps) {
		if (existing.get() == sp.get()) return;
	}
	g_front_shared_snaps[g_front_shared_snap_cursor++ & 7u] = sp;
}

[[nodiscard]] inline std::shared_ptr<const void> FindFrontSharedSnapshot(const void* ptr) noexcept {
	for (const auto& existing: g_front_shared_snaps) {
		if (existing.get() == ptr) return existing;
	}
	return {};
}

// The process-wide record thread (created on first use by the front).
RecordThread& Back();
// The record thread if it was created, else nullptr (watchdog).
inline RecordThread* BackIfCreated() noexcept {
	return g_back_created.load(std::memory_order_relaxed);
}
// True on the record thread.
[[nodiscard]] bool OnBackSlow() noexcept;
[[nodiscard]] inline bool OnBack() noexcept {
#if defined(__aarch64__)
	const auto back = g_back_tp.load(std::memory_order_relaxed);
	return __builtin_expect(back != 0u && back == CurrentThreadPointer(), 0);
#else
	if (__builtin_expect(g_back_created.load(std::memory_order_relaxed) == nullptr, 1)) {
		return false;
	}
	return OnBackSlow();
#endif
}
// Why the front drains the back stage (--perf-stats "drains:" counts and wait per cause).
enum class DrainCause : uint8_t {
	SyncCommand,    // a guest thread's synchronous command (reads back what queued jobs record)
	Packet,         // a PM4 packet the front runs inline (per opcode: "drain_ops")
	Suspend,        // the submission suspends (WAIT_REG_MEM, ...)
	EndOfStream,    // ProcessPm4 returns
	InlineDraw,     // a draw that runs on the front (metadata, resolve, depth copy)
	InlineDispatch, // a dispatch that runs on the front
	Other,
	Count
};

// Drains the back stage when called on the front with jobs outstanding; no-op elsewhere.
// `opcode`: the PM4 opcode for DrainCause::Packet.
void DrainForFront(DrainCause cause = DrainCause::Other, uint32_t opcode = 0);

// Installs the "[perf-wait]" section with the drain and walk fan-out counters (once).
void InstallReportSection();

} // namespace Libs::Graphics::GpuPipeline

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_GPUPIPELINE_H_
