#ifndef EMULATOR_SRC_COMMON_FASTTLS_H_
#define EMULATOR_SRC_COMMON_FASTTLS_H_

#include <atomic>
#include <cstdint>

namespace Common::FastTls {

inline std::atomic<uintptr_t> g_pm4_tp {0};
inline std::atomic<uint32_t>  g_pm4_tid {0};
inline std::atomic<uintptr_t> g_record_tp {0};
inline std::atomic<uint32_t>  g_record_tid {0};

[[nodiscard]] inline uintptr_t CurrentThreadPointer() noexcept {
#if defined(__aarch64__) || defined(__x86_64__)
	return reinterpret_cast<uintptr_t>(__builtin_thread_pointer());
#else
	return 0;
#endif
}

inline void RegisterPm4Thread(uint32_t tid) noexcept {
	g_pm4_tid.store(tid, std::memory_order_relaxed);
	g_pm4_tp.store(CurrentThreadPointer(), std::memory_order_release);
}

inline void UnregisterPm4Thread() noexcept {
	g_pm4_tp.store(0, std::memory_order_release);
	g_pm4_tid.store(0, std::memory_order_relaxed);
}

inline void RegisterRecordThread(uint32_t tid = 0) noexcept {
	g_record_tid.store(tid, std::memory_order_relaxed);
	g_record_tp.store(CurrentThreadPointer(), std::memory_order_release);
}

inline void UnregisterRecordThread() noexcept {
	g_record_tp.store(0, std::memory_order_release);
	g_record_tid.store(0, std::memory_order_relaxed);
}

[[nodiscard]] inline bool IsPm4Thread() noexcept {
#if defined(__aarch64__) || defined(__x86_64__)
	const auto tp = g_pm4_tp.load(std::memory_order_relaxed);
	return tp != 0 && tp == CurrentThreadPointer();
#else
	return false;
#endif
}

// Fast nonzero TID lookup for both hot GPU pipeline threads (PM4 Front & KytyGpuRecord Back)
// with a single thread-pointer read (0 means caller should fall back to ordinary thread_local).
[[nodiscard]] inline uint32_t TryFastTid() noexcept {
#if defined(__aarch64__) || defined(__x86_64__)
	const auto tp = CurrentThreadPointer();
	if (tp != 0) [[likely]] {
		if (tp == g_record_tp.load(std::memory_order_relaxed)) {
			return g_record_tid.load(std::memory_order_relaxed);
		}
		if (tp == g_pm4_tp.load(std::memory_order_relaxed)) {
			return g_pm4_tid.load(std::memory_order_relaxed);
		}
	}
#endif
	return 0;
}

// Eliminates dynamic TLSDESC calls in shared libraries for both hot GPU pipeline threads
// (PM4 Front and KytyGpuRecord Back), falling back to ordinary thread_local on other threads.
template <typename T, typename Tag>
class Slot {
public:
	[[nodiscard]] static T& Get() noexcept {
#if defined(__aarch64__) || defined(__x86_64__)
		const auto tp = CurrentThreadPointer();
		if (tp != 0) [[likely]] {
			if (tp == g_pm4_tp.load(std::memory_order_relaxed)) [[likely]] {
				return s_pm4;
			}
			if (tp == g_record_tp.load(std::memory_order_relaxed)) {
				return s_record;
			}
		}
#endif
		static thread_local T s_other {};
		return s_other;
	}

private:
	inline static T s_pm4 {};
	inline static T s_record {};
};

} // namespace Common::FastTls

#endif // EMULATOR_SRC_COMMON_FASTTLS_H_
