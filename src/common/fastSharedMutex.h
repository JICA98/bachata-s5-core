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
