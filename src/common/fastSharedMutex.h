#ifndef EMULATOR_SRC_COMMON_FASTSHAREDMUTEX_H_
#define EMULATOR_SRC_COMMON_FASTSHAREDMUTEX_H_

// A reader/writer lock for locks that the GPU command thread takes shared on every guest-memory
// read. libc++'s std::shared_mutex locks and unlocks an ordinary mutex for each lock_shared and
// again for each unlock_shared; a pthread rwlock takes one atomic operation when there is no writer.
// It has the interface of std::shared_mutex, so std::shared_lock, std::unique_lock and
// std::lock_guard work with it.

#if defined(_WIN32)

#include <shared_mutex>

namespace Common {
using FastSharedMutex = std::shared_mutex;
} // namespace Common

#elif defined(__linux__)

#include <atomic>
#include <climits>
#include <cstdint>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace Common {

// Inline atomic reader/writer lock with Linux futex slow path.
// Uncontended lock_shared / unlock_shared is a single inline atomic fetch_add / fetch_sub
// with zero PLT calls into libc pthread_rwlock.
class FastSharedMutex {
public:
	FastSharedMutex()                                  = default;
	~FastSharedMutex()                                 = default;
	FastSharedMutex(const FastSharedMutex&)            = delete;
	FastSharedMutex& operator=(const FastSharedMutex&) = delete;

	void lock() noexcept {
		uint32_t expected = 0u;
		if (__builtin_expect(
		        m_state.compare_exchange_strong(expected, kWriterActive, std::memory_order_acquire,
		                                        std::memory_order_relaxed),
		        1)) {
			return;
		}
		LockSlow();
	}

	bool try_lock() noexcept {
		uint32_t expected = 0u;
		return m_state.compare_exchange_strong(expected, kWriterActive, std::memory_order_acquire,
		                                       std::memory_order_relaxed);
	}

	void unlock() noexcept {
		m_state.fetch_and(~kWriterActive, std::memory_order_seq_cst);
		if (__builtin_expect(m_waiters.load(std::memory_order_seq_cst) != 0u, 0)) {
			FutexWakeAll();
		}
	}

	void lock_shared() noexcept {
		const uint32_t prev = m_state.fetch_add(1u, std::memory_order_acquire);
		if (__builtin_expect((prev & (kWriterActive | kWriterWaiting)) == 0u, 1)) {
			return;
		}
		LockSharedSlowAfterAdd();
	}

	bool try_lock_shared() noexcept {
		uint32_t s = m_state.load(std::memory_order_relaxed);
		while ((s & (kWriterActive | kWriterWaiting)) == 0u) {
			if (m_state.compare_exchange_weak(s, s + 1u, std::memory_order_acquire,
			                                  std::memory_order_relaxed)) {
				return true;
			}
		}
		return false;
	}

	void unlock_shared() noexcept {
		const uint32_t prev = m_state.fetch_sub(1u, std::memory_order_release);
		if (__builtin_expect((prev & kReaderMask) == 1u && (prev & kWriterWaiting) != 0u, 0)) {
			FutexWakeAll();
		}
	}

private:
	static constexpr uint32_t kWriterActive  = 0x80000000u;
	static constexpr uint32_t kWriterWaiting = 0x40000000u;
	static constexpr uint32_t kReaderMask    = 0x3FFFFFFFu;

	void FutexWait(uint32_t expected) noexcept {
		::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&m_state), FUTEX_WAIT_PRIVATE, expected,
		          nullptr, nullptr, 0);
	}

	void FutexWakeAll() noexcept {
		::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&m_state), FUTEX_WAKE_PRIVATE, INT_MAX,
		          nullptr, nullptr, 0);
	}

	__attribute__((noinline)) void LockSlow() noexcept {
		m_waiters.fetch_add(1u, std::memory_order_seq_cst);
		m_writer_waiters.fetch_add(1u, std::memory_order_seq_cst);
		for (;;) {
			uint32_t s = m_state.load(std::memory_order_seq_cst);
			if ((s & (kWriterActive | kReaderMask)) == 0u) {
				if (m_state.compare_exchange_weak(s, (s & kWriterWaiting) | kWriterActive,
				                                  std::memory_order_acquire,
				                                  std::memory_order_relaxed)) {
					if (m_writer_waiters.fetch_sub(1u, std::memory_order_seq_cst) == 1u) {
						m_state.fetch_and(~kWriterWaiting, std::memory_order_release);
					}
					m_waiters.fetch_sub(1u, std::memory_order_relaxed);
					return;
				}
				continue;
			}
			if ((s & kWriterWaiting) == 0u) {
				if (!m_state.compare_exchange_weak(s, s | kWriterWaiting, std::memory_order_relaxed,
				                                   std::memory_order_relaxed)) {
					continue;
				}
				s |= kWriterWaiting;
			}
			FutexWait(s);
		}
	}

	__attribute__((noinline)) void LockSharedSlowAfterAdd() noexcept {
		const uint32_t prev = m_state.fetch_sub(1u, std::memory_order_release);
		if ((prev & kReaderMask) == 1u && (prev & kWriterWaiting) != 0u) {
			FutexWakeAll();
		}
		m_waiters.fetch_add(1u, std::memory_order_seq_cst);
		for (;;) {
			uint32_t s = m_state.load(std::memory_order_seq_cst);
			if ((s & (kWriterActive | kWriterWaiting)) == 0u) {
				if (m_state.compare_exchange_weak(s, s + 1u, std::memory_order_acquire,
				                                  std::memory_order_relaxed)) {
					m_waiters.fetch_sub(1u, std::memory_order_relaxed);
					return;
				}
				continue;
			}
			FutexWait(s);
		}
	}

	std::atomic<uint32_t> m_state {0};
	std::atomic<uint32_t> m_waiters {0};
	std::atomic<uint32_t> m_writer_waiters {0};
};

} // namespace Common

#else

#include <pthread.h>

namespace Common {

class FastSharedMutex {
public:
	FastSharedMutex() { pthread_rwlock_init(&m_lock, nullptr); }
	~FastSharedMutex() { pthread_rwlock_destroy(&m_lock); }
	FastSharedMutex(const FastSharedMutex&)            = delete;
	FastSharedMutex& operator=(const FastSharedMutex&) = delete;

	void lock() { pthread_rwlock_wrlock(&m_lock); }
	bool try_lock() { return pthread_rwlock_trywrlock(&m_lock) == 0; }
	void unlock() { pthread_rwlock_unlock(&m_lock); }
	void lock_shared() { pthread_rwlock_rdlock(&m_lock); }
	bool try_lock_shared() { return pthread_rwlock_tryrdlock(&m_lock) == 0; }
	void unlock_shared() { pthread_rwlock_unlock(&m_lock); }

private:
	pthread_rwlock_t m_lock;
};

} // namespace Common

#endif

#endif /* EMULATOR_SRC_COMMON_FASTSHAREDMUTEX_H_ */
