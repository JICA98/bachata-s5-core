#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_

#include "common/assert.h"
#include "common/fastTls.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/regionManager.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class MemoryTracker final {
public:
	explicit MemoryTracker(PageManager& page_manager);
	~MemoryTracker();

	KYTY_CLASS_NO_COPY(MemoryTracker);

	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	void               MarkRegionAsCpuModified(uint64_t vaddr, uint64_t size);
	void               MarkRegionAsGpuModified(uint64_t vaddr, uint64_t size);
	void               UnmarkRegionAsGpuModified(uint64_t vaddr, uint64_t size);
	// Releases the GPU's claim on the range's pages and gives them to the CPU in one critical
	// section. As two calls the two halves are not atomic: a SynchronizeBuffer on another thread
	// can mark a page GPU-dirty in between, and RegionManager then exits on "CPU dirty state
	// conflicts with GPU dirty state" (or the mirror message) over a page that a command still in
	// flight names. The claim covers whole pages, not just the requested bytes, which is strictly
	// more than the pair of calls did and costs only redundant uploads.
	void               TakeGpuPagesForCpu(uint64_t vaddr, uint64_t size);
	void               UntrackMemory(uint64_t vaddr, uint64_t size);
	// Queue after changing ownership; a concurrent drain must not consume an event
	// before the dirty pages it describes become visible.
	void                   QueueBdaSync(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool     HasBdaSyncPending() const noexcept {
		return m_has_bda_sync.load(std::memory_order_acquire);
	}
	[[nodiscard]] RangeSet TakeBdaSync();
	// Removes protection from a range and flushes GPU-owned data when required.
	template <typename Flush>
	void InvalidateRegion(uint64_t vaddr, uint64_t size, Flush&& on_flush) noexcept {
		static_assert(std::is_invocable_v<Flush&>);
		CheckNotInUploadCallback();

		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			const bool should_flush = [&] {
				// Perform both the GPU modification check and CPU state change with the lock in
				// case the GPU thread is racing to mark the page modified. If a flush is needed,
				// on_flush performs the CPU state change.
				std::scoped_lock lock(manager->lock);
				if (manager->IsModified<DirtySource::Gpu>(offset, bytes)) {
					return true;
				}
				manager->ChangeState<DirtySource::Cpu, true>(manager->GetCpuAddr() + offset, bytes);
				return false;
			}();
			if (should_flush) {
				on_flush();
			}
		});
		QueueBdaSync(vaddr, size);
	}
	// See RegionManager::MarkCleanPagesCpuModified. Returns the pages made writable.
	uint32_t MarkCleanPagesCpuModified(uint64_t vaddr, uint64_t size) noexcept {
		CheckNotInUploadCallback();
		uint32_t changed = 0;
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			std::scoped_lock lock(manager->lock);
			changed += manager->MarkCleanPagesCpuModified(manager->GetCpuAddr() + offset, bytes);
		});
		if (changed != 0) {
			QueueBdaSync(vaddr, size);
		}
		return changed;
	}
#if KYTY_BUILD == KYTY_BUILD_DEBUG
	void ValidateGpuDirtyPages(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
	                           const char* operation) const noexcept;
	void ValidateGpuDirtyOwnership(const RangeSet& dirty, uint64_t vaddr, uint64_t size,
	                               const char* operation);
#else
	void ValidateGpuDirtyPages(const RangeSet&, uint64_t, uint64_t, const char*) const noexcept {}
	void ValidateGpuDirtyOwnership(const RangeSet&, uint64_t, uint64_t, const char*) {}
#endif

	template <bool clear, typename Func>
	void ForEachDownloadRange(uint64_t vaddr, uint64_t size, Func&& func) {
		static_assert(std::is_nothrow_invocable_v<Func&, uint64_t, uint64_t>);
		CheckNotInUploadCallback();
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			std::scoped_lock lock(manager->lock);
			const auto       address = manager->GetCpuAddr() + offset;
			manager->template ForEachModifiedRange<DirtySource::Gpu, false>(address, bytes, func);
			if constexpr (clear) {
				manager->template ChangeState<DirtySource::Gpu, false>(address, bytes);
			}
		});
	}

	template <typename RangeFunc, typename UploadFunc>
	void ForEachUploadRange(uint64_t vaddr, uint64_t size, bool is_written, RangeFunc&& range_func,
	                        UploadFunc&& upload_func) {
		static_assert(std::is_nothrow_invocable_v<RangeFunc&, uint64_t, uint64_t>);
		static_assert(std::is_nothrow_invocable_v<UploadFunc&>);
		CheckNotInUploadCallback();
		struct UploadCallbackGuard {
			MemoryTracker*       self;
			const MemoryTracker*& slot;
			const MemoryTracker* prev;
			UploadCallbackGuard(MemoryTracker* s) noexcept
			    : self(s), slot(UploadOwnerSlot()), prev(std::exchange(slot, s)) {
				self->m_active_upload_callbacks.fetch_add(1u, std::memory_order_relaxed);
			}
			~UploadCallbackGuard() noexcept {
				slot = prev;
				self->m_active_upload_callbacks.fetch_sub(1u, std::memory_order_relaxed);
			}
		} upload_guard(this);
		Iterate<true>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			manager->lock.lock();
			manager->ForEachModifiedRange<DirtySource::Cpu, true>(manager->GetCpuAddr() + offset,
			                                                      bytes, range_func);
			if (!is_written) {
				manager->lock.unlock();
			}
		});
		upload_func();
		if (is_written) {
			Iterate<false>(vaddr, size,
			               [](RegionManager* manager, uint64_t offset, uint64_t bytes) {
				               manager->template ChangeState<DirtySource::Gpu, true>(
				                   manager->GetCpuAddr() + offset, bytes);
				               manager->lock.unlock();
			               });
		}
	}

	// Marks a non-CPU-modified range as GPU-modified (mprotect read-only) without requiring
	// a Vulkan upload pass. Returns false if any overlapping page is currently CPU-modified.
	[[nodiscard]] bool MarkCleanRangeGpuModified(uint64_t vaddr, uint64_t size) {
		bool clean = true;
		Iterate<true>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			std::scoped_lock lock(manager->lock);
			if (manager->template IsModified<DirtySource::Cpu>(offset, bytes)) {
				clean = false;
			}
		});
		if (!clean) {
			return false;
		}
		bool ok = true;
		Iterate<false>(vaddr, size, [&](RegionManager* manager, uint64_t offset, uint64_t bytes) {
			std::scoped_lock lock(manager->lock);
			if (manager->template IsModified<DirtySource::Cpu>(offset, bytes)) {
				ok = false;
				return;
			}
			manager->template ChangeState<DirtySource::Gpu, true>(manager->GetCpuAddr() + offset,
			                                                      bytes);
		});
		return ok;
	}

	// Runs write_fn() while holding the RegionManager lock(s) on [vaddr, vaddr + size) ONLY IF
	// every overlapping page is clean (neither CPU-modified nor GPU-modified). Keeps the page
	// clean (PROT_READ) so guest CPU reads see the new bytes without faulting and guest CPU writes
	// take the normal clean write-fault / OpenWriteWindow path instead of SendCommandSync.
	template <typename WriteFn>
	[[nodiscard]] bool WriteBackingIfClean(uint64_t vaddr, uint64_t size, WriteFn&& write_fn) {
		if (size == 0 || size > TRACKER_REGION_SIZE) {
			return false;
		}
		CheckNotInUploadCallback();
		const uint64_t idx0 = vaddr / TRACKER_REGION_SIZE;
		const uint64_t idx1 = (vaddr + size - 1u) / TRACKER_REGION_SIZE;
		if (idx0 == idx1) {
			auto* manager = m_regions[idx0].load(std::memory_order_acquire);
			if (manager == nullptr) {
				manager = GetOrCreateRegion(idx0);
			}
			const uint64_t offset = vaddr % TRACKER_REGION_SIZE;
			std::scoped_lock lock(manager->lock);
			if (manager->template IsModified<DirtySource::Cpu>(offset, size) ||
			    manager->template IsModified<DirtySource::Gpu>(offset, size)) {
				return false;
			}
			return write_fn();
		}
		if (idx1 != idx0 + 1u) {
			return false;
		}
		auto* m0 = m_regions[idx0].load(std::memory_order_acquire);
		if (m0 == nullptr) m0 = GetOrCreateRegion(idx0);
		auto* m1 = m_regions[idx1].load(std::memory_order_acquire);
		if (m1 == nullptr) m1 = GetOrCreateRegion(idx1);
		const uint64_t off0   = vaddr % TRACKER_REGION_SIZE;
		const uint64_t bytes0 = TRACKER_REGION_SIZE - off0;
		const uint64_t bytes1 = size - bytes0;
		std::scoped_lock lock0(m0->lock);
		std::scoped_lock lock1(m1->lock);
		if (m0->template IsModified<DirtySource::Cpu>(off0, bytes0) ||
		    m0->template IsModified<DirtySource::Gpu>(off0, bytes0) ||
		    m1->template IsModified<DirtySource::Cpu>(0, bytes1) ||
		    m1->template IsModified<DirtySource::Gpu>(0, bytes1)) {
			return false;
		}
		return write_fn();
	}

private:
	static constexpr size_t REGION_COUNT = TRACKER_ADDRESS_SIZE / TRACKER_REGION_SIZE;
	struct UploadOwnerTag {};
	static const MemoryTracker*& UploadOwnerSlot() noexcept {
		return Common::FastTls::Slot<const MemoryTracker*, UploadOwnerTag>::Get();
	}

	void CheckNotInUploadCallback() const noexcept {
		if (__builtin_expect(m_active_upload_callbacks.load(std::memory_order_relaxed) != 0u, 0)) {
			if (UploadOwnerSlot() == this) {
				EXIT("memory tracker re-entered from upload callback\n");
			}
		}
	}

	template <bool create, typename Func>
	bool Iterate(uint64_t vaddr, uint64_t size, Func&& func) {
		ValidateRange(vaddr, size);
		using Result = std::invoke_result_t<Func, RegionManager*, uint64_t, uint64_t>;
		constexpr bool returns_bool = std::is_same_v<Result, bool>;
		uint64_t       remaining    = size;
		uint64_t       index        = vaddr / TRACKER_REGION_SIZE;
		uint64_t       offset       = vaddr % TRACKER_REGION_SIZE;
		while (remaining != 0) {
			const auto bytes   = std::min(TRACKER_REGION_SIZE - offset, remaining);
			auto*      manager = m_regions[index].load(std::memory_order_acquire);
			if (manager == nullptr && create) {
				manager = GetOrCreateRegion(index);
			}
			if (manager != nullptr) {
				if constexpr (returns_bool) {
					if (func(manager, offset, bytes)) {
						return true;
					}
				} else {
					func(manager, offset, bytes);
				}
			}
			remaining -= bytes;
			offset = 0;
			index++;
		}
		return false;
	}

	static void    ValidateRange(uint64_t vaddr, uint64_t size);
	RegionManager* GetOrCreateRegion(uint64_t index);

	std::unique_ptr<std::atomic<RegionManager*>[]> m_regions;
	std::vector<std::unique_ptr<RegionManager>>    m_region_storage;
	std::mutex                                     m_region_mutex;
	std::mutex                                     m_bda_sync_mutex;
	std::atomic<uint32_t>                          m_active_upload_callbacks {0};
	std::atomic<bool>                              m_has_bda_sync {false};
	RangeSet                                       m_bda_sync;
	PageManager&                                   m_page_manager;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_MEMORYTRACKER_H_
