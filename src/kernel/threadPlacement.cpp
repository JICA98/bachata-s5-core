#include "kernel/threadPlacement.h"

#include <charconv>
#include <cstdlib>
#include <string>

#if defined(__linux__) || defined(__ANDROID__)

#include "common/logging/log.h"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <dirent.h>
#include <dlfcn.h>
#include <mutex>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace Kernel::ThreadPlacement {

namespace {

constexpr int     kPin       = 1;
constexpr int     kHint      = 2;
constexpr int     kExclusive = 4;
constexpr int     kSplit     = 8;
constexpr int     kMaxCpus   = 64;
constexpr int64_t kPollNs    = 1'000'000'000;
// ADPF target: 60 fps frame budget so the governor holds prime-core clocks high.
constexpr int64_t kHintTargetNs = 16'666'666;

struct Cpus {
	cpu_set_t all {};
	cpu_set_t fast {};
	cpu_set_t rest {};
	int       fast_count        = 0;
	long      best_khz          = 0;
	// kSplit: the prime cluster (highest cpuinfo_max_freq) and the other cores.
	cpu_set_t prime {};
	cpu_set_t non_prime {};
	int       prime_count       = 0;
	long      prime_max_khz     = 0;
	long      non_prime_max_khz = 0;
	// Dedicated 2-core pair for Front + Back (prime when prime >= non_prime, else top-2 non_prime).
	cpu_set_t fast_pair {};
	cpu_set_t fast_pair_rest {};
	int       fast_pair_count   = 0;
	uint64_t  fast_pair_mask    = 0;
};

// ADPF (API 33+), resolved at run time: the app's minSdk is 31.
struct HintApi {
	using GetManager  = void* (*)();
	using Create      = void* (*)(void*, const int32_t*, size_t, int64_t);
	using Report      = int (*)(void*, int64_t);
	using Close       = void (*)(void*);
	GetManager get_manager = nullptr;
	Create     create      = nullptr;
	Report     report      = nullptr;
	Close      close       = nullptr;
	bool       loaded      = false;
};

std::mutex           g_mutex;
std::vector<int32_t> g_critical;
std::atomic<int>     g_mode {-1};
int                  g_applied_mode = 0;
size_t               g_applied_critical = 0;
int64_t              g_next_poll_ns     = 0;
bool                 g_others_split     = false; // non-critical threads are kept off the prime cores
std::atomic<bool>    g_pipelined {false};      // NotePipelined: split mode applies only while true
std::atomic<void*>   g_session {nullptr};
HintApi              g_hint;

int32_t g_pm4_tid = 0;
bool ReservePm4() {
	static const bool enabled = ReservePm4Requested(std::getenv("KYTY_DS_RESERVE_PM4"),
	                                                 std::getenv("KYTY_UFC6_RESERVE_PM4"));
	return enabled;
}

int64_t NowNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

int32_t Tid() {
	return static_cast<int32_t>(syscall(SYS_gettid));
}

long ReadFreq(int cpu, const char* file) {
	char path[96];
	std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/%s", cpu, file);
	std::FILE* f = std::fopen(path, "r");
	if (f == nullptr) {
		return -1;
	}
	long value = -1;
	if (std::fscanf(f, "%ld", &value) != 1) {
		value = -1;
	}
	std::fclose(f);
	return value;
}

// The cores whose current frequency limit (scaling_max_freq: thermal mitigation lowers it, and
// on a hot Snapdragon 8 Elite the 4.32 GHz prime cores are capped below the 3.53 GHz cores) is
// the highest. Re-read on every poll.
Cpus ReadCpus() {
	Cpus result;
	CPU_ZERO(&result.all);
	CPU_ZERO(&result.fast);
	CPU_ZERO(&result.rest);
	long       freq[kMaxCpus] {};
	long       hw_max[kMaxCpus] {};
	long       best   = -1;
	const long online = sysconf(_SC_NPROCESSORS_CONF);
	const int  count  = online > 0 && online < kMaxCpus ? static_cast<int>(online) : 0;
	for (int cpu = 0; cpu < count; cpu++) {
		freq[cpu] = ReadFreq(cpu, "scaling_max_freq");
		if (freq[cpu] <= 0) {
			freq[cpu] = ReadFreq(cpu, "cpuinfo_max_freq");
		}
		best = freq[cpu] > best ? freq[cpu] : best;
		CPU_SET(cpu, &result.all);
		hw_max[cpu] = ReadFreq(cpu, "cpuinfo_max_freq");
	}
	CPU_ZERO(&result.prime);
	CPU_ZERO(&result.non_prime);
	const uint64_t prime = PrimeMask(hw_max, count);
	for (int cpu = 0; cpu < count && prime != 0; cpu++) {
		if (((prime >> static_cast<unsigned>(cpu)) & 1u) != 0) {
			CPU_SET(cpu, &result.prime);
			result.prime_count++;
			if (freq[cpu] > result.prime_max_khz) {
				result.prime_max_khz = freq[cpu];
			}
		} else {
			CPU_SET(cpu, &result.non_prime);
			if (freq[cpu] > result.non_prime_max_khz) {
				result.non_prime_max_khz = freq[cpu];
			}
		}
	}
	// Never collapse cpus.fast to 1 core when >= 2 cores exist (per-core thermal steps on
	// Snapdragon 8 Elite can leave 1 core slightly higher, which would trap both Front and Back
	// on a single core). Include all cores within 85% of best_khz, padded to at least 2 cores.
	const long fast_floor = best > 0 ? (best * 85) / 100 : -1;
	for (int cpu = 0; cpu < count; cpu++) {
		if (freq[cpu] >= fast_floor && best > 0) {
			CPU_SET(cpu, &result.fast);
			result.fast_count++;
		} else {
			CPU_SET(cpu, &result.rest);
		}
	}
	while (result.fast_count < 2 && result.fast_count < count) {
		int  best_cpu = -1;
		long best_rem = -1;
		for (int cpu = count - 1; cpu >= 0; --cpu) {
			if (!CPU_ISSET(cpu, &result.fast) && freq[cpu] > best_rem) {
				best_rem = freq[cpu];
				best_cpu = cpu;
			}
		}
		if (best_cpu < 0) break;
		CPU_SET(best_cpu, &result.fast);
		CPU_CLR(best_cpu, &result.rest);
		result.fast_count++;
	}
	// Uniform limits: nothing to pin to for kPin.
	if (result.fast_count == count) {
		CPU_ZERO(&result.fast);
		result.fast_count = 0;
	}
	// Build dedicated 2-core split set: prime cluster when prime is at least as fast as non_prime,
	// else the 2 highest-frequency non_prime cores (preferring higher core indices away from IRQ cpu0).
	CPU_ZERO(&result.fast_pair);
	CPU_ZERO(&result.fast_pair_rest);
	if (result.prime_count >= 2 && result.prime_max_khz >= result.non_prime_max_khz) {
		result.fast_pair       = result.prime;
		result.fast_pair_rest  = result.non_prime;
		result.fast_pair_count = result.prime_count;
		result.fast_pair_mask  = prime;
	} else if (count >= 4) {
		uint64_t picked = 0;
		for (int k = 0; k < 2; ++k) {
			int  best_cpu = -1;
			long best_f   = -1;
			for (int cpu = count - 1; cpu >= 0; --cpu) {
				if ((picked & (uint64_t {1u} << cpu)) != 0u) continue;
				if (freq[cpu] > best_f) {
					best_f   = freq[cpu];
					best_cpu = cpu;
				}
			}
			if (best_cpu < 0) break;
			picked |= uint64_t {1u} << best_cpu;
			CPU_SET(best_cpu, &result.fast_pair);
			result.fast_pair_count++;
		}
		for (int cpu = 0; cpu < count; ++cpu) {
			if ((picked & (uint64_t {1u} << cpu)) == 0u) {
				CPU_SET(cpu, &result.fast_pair_rest);
			}
		}
		result.fast_pair_mask = picked;
	}
	result.best_khz = best;
	return result;
}

Cpus g_cpus;

const Cpus& GetCpus() {
	return g_cpus;
}

bool SetAffinity(int32_t tid, const cpu_set_t& set) {
	return sched_setaffinity(tid, sizeof(set), &set) == 0;
}

bool IsCritical(int32_t tid) {
	for (const auto id: g_critical) {
		if (id == tid) {
			return true;
		}
	}
	return false;
}

// Every thread of the process that is not critical: all cores, or `others` (exclusive).
void PlaceOthers(bool exclusive, const cpu_set_t& others, bool only_pm4) {
	const auto& cpus = GetCpus();
	DIR*        dir  = opendir("/proc/self/task");
	if (dir == nullptr) {
		return;
	}
	while (const auto* entry = readdir(dir)) {
		const auto tid = static_cast<int32_t>(std::strtol(entry->d_name, nullptr, 10));
		if (tid > 0 && (only_pm4 ? tid != g_pm4_tid : !IsCritical(tid))) {
			SetAffinity(tid, exclusive ? others : cpus.all);
		}
	}
	closedir(dir);
}

void LoadHintApi() {
	if (g_hint.loaded) {
		return;
	}
	g_hint.loaded = true;
	void* lib     = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
	if (lib == nullptr) {
		return;
	}
	g_hint.get_manager = reinterpret_cast<HintApi::GetManager>(dlsym(lib, "APerformanceHint_getManager"));
	g_hint.create      = reinterpret_cast<HintApi::Create>(dlsym(lib, "APerformanceHint_createSession"));
	g_hint.report = reinterpret_cast<HintApi::Report>(dlsym(lib, "APerformanceHint_reportActualWorkDuration"));
	g_hint.close  = reinterpret_cast<HintApi::Close>(dlsym(lib, "APerformanceHint_closeSession"));
}

void CloseSession() {
	auto* session = g_session.exchange(nullptr);
	if (session != nullptr && g_hint.close != nullptr) {
		g_hint.close(session);
	}
}

void OpenSession() {
	LoadHintApi();
	if (g_hint.get_manager == nullptr || g_hint.create == nullptr || g_hint.report == nullptr ||
	    g_critical.empty()) {
		LOGF("ThreadPlacement: ADPF hint session unavailable\n");
		return;
	}
	void* manager = g_hint.get_manager();
	void* session = manager != nullptr
	                    ? g_hint.create(manager, g_critical.data(), g_critical.size(), kHintTargetNs)
	                    : nullptr;
	LOGF("ThreadPlacement: ADPF hint session over %zu threads: %s\n", g_critical.size(),
	     session != nullptr ? "ok" : "failed");
	g_session.store(session);
}

// Caller holds g_mutex.
void Apply(int mode) {
	const auto previous = g_cpus;
	g_cpus              = ReadCpus();
	const auto& cpus    = GetCpus();
	if (!CPU_EQUAL(&previous.fast, &cpus.fast) && (mode & kPin) != 0) {
		LOGF("ThreadPlacement: fastest cores now %d at %ld kHz\n", cpus.fast_count, cpus.best_khz);
	}
	// Use dedicated 2-core split placement on the fastest cluster (prime when prime >= non_prime,
	// else the 2 fastest non_prime cores) so Front and Back always run on 2 separate high-clock
	// cores without preempting each other or being preempted by guest workers.
	const bool  prime_is_fastest = cpus.prime_count > 0 &&
	                               (cpus.prime_max_khz >= cpus.non_prime_max_khz);
	const bool  split        = (mode & kSplit) != 0 && cpus.fast_pair_count >= 2;
	const bool  prefer_prime = !split && (mode & kPreferPrime) != 0 && prime_is_fastest;
	const bool  pin          = !split && !prefer_prime && (mode & kPin) != 0 &&
	                           cpus.fast_count >= 2;
	static int      prev_cluster_state = -1;
	static uint64_t prev_pair_mask     = UINT64_MAX;
	static long     prev_best_khz      = -1;
	static long     prev_prime_khz     = -1;
	const int       cluster_state      = (split ? 1 : 0) | (prefer_prime ? 2 : 0) | (pin ? 4 : 0);
	if (cluster_state != prev_cluster_state || cpus.fast_pair_mask != prev_pair_mask ||
	    cpus.best_khz != prev_best_khz || cpus.prime_max_khz != prev_prime_khz) {
		char line[224];
		std::snprintf(line, sizeof(line),
		              "ThreadPlacement: cluster split=%d prefer_prime=%d pin=%d pair=0x%llx fast=%d(%ldkHz) prime=%d(%ldkHz) nonprime=%ldkHz crit=%zu\n",
		              split ? 1 : 0, prefer_prime ? 1 : 0, pin ? 1 : 0,
		              static_cast<unsigned long long>(cpus.fast_pair_mask),
		              cpus.fast_count, cpus.best_khz, cpus.prime_count, cpus.prime_max_khz,
		              cpus.non_prime_max_khz, g_critical.size());
		Log::WriteToConsoleAndLog(line);
		prev_cluster_state = cluster_state;
		prev_pair_mask     = cpus.fast_pair_mask;
		prev_best_khz      = cpus.best_khz;
		prev_prime_khz     = cpus.prime_max_khz;
	}
	bool pm4_pinned = false;
	for (const auto tid: g_critical) {
		const cpu_set_t& target = split ? cpus.fast_pair
		                                : (prefer_prime ? cpus.prime : (pin ? cpus.fast : cpus.all));
		const bool placed = SetAffinity(tid, target);
		if (tid == g_pm4_tid && prefer_prime) pm4_pinned = placed;
	}
	const bool reserve = ShouldReservePm4(ReservePm4(), prefer_prime, pm4_pinned,
	                                      CPU_COUNT(&cpus.non_prime) > 0);
	static bool previous_reserve = false;
	if (reserve != previous_reserve || (ReservePm4() && mode != g_applied_mode)) {
        char line[192];
        std::snprintf(line,sizeof(line),
            "ThreadPlacement: reserve_pm4=%d requested=%d pm4_pinned=%d tid=%d other_cores=%d\n",
            reserve ? 1 : 0, ReservePm4() ? 1 : 0, pm4_pinned ? 1 : 0,
            g_pm4_tid, CPU_COUNT(&cpus.non_prime));
        Log::WriteToConsoleAndLog(line);
		previous_reserve = reserve;
	}
	const bool exclusive = reserve || split || (pin && (mode & kExclusive) != 0);
	if (exclusive || g_others_split || (g_applied_mode & (kExclusive | kSplit)) != 0) {
		const cpu_set_t& others = split ? cpus.fast_pair_rest
		                                : (reserve ? cpus.non_prime : cpus.rest);
		PlaceOthers(exclusive, others, reserve);
	}
	g_others_split = split || reserve;
	const bool hint_now    = (mode & kHint) != 0;
	const bool hint_before = (g_applied_mode & kHint) != 0;
	if (hint_before && (!hint_now || g_applied_critical != g_critical.size())) {
		CloseSession();
	}
	if (hint_now && g_session.load() == nullptr) {
		OpenSession();
	}
	if (mode != g_applied_mode || g_applied_critical != g_critical.size()) {
		LOGF("ThreadPlacement: mode %d (pin=%d exclusive=%d hint=%d split=%d prime_prefer=%d over %d prime cores) over %zu "
		     "critical threads\n",
		     mode, pin ? 1 : 0, exclusive ? 1 : 0, hint_now ? 1 : 0, split ? 1 : 0,
	     prefer_prime ? 1 : 0, cpus.prime_count,
		     g_critical.size());
	}
	g_applied_mode     = mode;
	g_applied_critical = g_critical.size();
}

// Split mode only for the two-stage GPU thread (front + record thread).
int WantedMode(int mode) {
	return g_pipelined.load(std::memory_order_relaxed) ? mode : (mode & ~kSplit);
}

int StartMode() {
#if defined(__ANDROID__)
	constexpr bool kAndroid = true;
#else
	constexpr bool kAndroid = false;
#endif
	return StartModeFrom(std::getenv("KYTY_CPU_PLACE"), kAndroid);
}

bool NameIsCritical(std::string_view name) {
	static const std::string filter = [] {
		const char* value = std::getenv("KYTY_CPU_CRITICAL");
		return value != nullptr ? std::string(value) : std::string();
	}();
	if (filter.empty() || name.empty()) {
		return false;
	}
	size_t begin = 0;
	while (begin <= filter.size()) {
		const size_t end   = filter.find_first_of(",;|", begin);
		const auto   token = std::string_view(filter).substr(begin, end == std::string::npos ? std::string::npos
		                                                                                      : end - begin);
		if (!token.empty() && name.find(token) != std::string_view::npos) {
			return true;
		}
		if (end == std::string::npos) {
			break;
		}
		begin = end + 1;
	}
	return false;
}

} // namespace

// KYTY_CPU_UCLAMP_MIN=<1..1024>: asks the scheduler to count the GPU command thread as at least this
// loaded (utilization clamp). The thread waits on the GPU for part of every frame, so the governor
// otherwise lowers the clock of its core although the frame is limited by this thread. Unset: no
// request. The kernel or the app's system call filter may refuse it; the result is logged.
void RequestClockFloor(int32_t tid) {
	static const long floor = [] {
		const char* value = std::getenv("KYTY_CPU_UCLAMP_MIN");
		return value != nullptr ? std::strtol(value, nullptr, 10) : 0L;
	}();
	if (floor <= 0 || floor > 1024) {
		return;
	}
	struct Attr {
		uint32_t size, policy;
		uint64_t flags;
		int32_t  nice;
		uint32_t priority;
		uint64_t runtime, deadline, period;
		uint32_t util_min, util_max;
	} attr {};
	constexpr uint64_t kKeepPolicy = 0x08, kKeepParams = 0x10, kUtilClampMin = 0x20;
	attr.size     = sizeof(attr);
	attr.flags    = kKeepPolicy | kKeepParams | kUtilClampMin;
	attr.util_min = static_cast<uint32_t>(floor);
	const long result = syscall(SYS_sched_setattr, tid, &attr, 0);
	char line[128];
	std::snprintf(line, sizeof(line), "ThreadPlacement: clock floor %ld for thread %d: %s\n", floor, tid,
	              result == 0 ? "ok" : std::strerror(errno));
	Log::WriteToConsoleAndLog(line);
}

void RegisterCurrentThread(Role role, std::string_view name) {
	const bool critical = role == Role::GpuCommand || role == Role::GpuRecord || NameIsCritical(name);
	std::lock_guard lock(g_mutex);
	if (g_mode.load() < 0) {
		g_mode.store(StartMode());
	}
	const auto tid = Tid();
	if (role == Role::GpuCommand) g_pm4_tid = tid;
	if (role == Role::GpuCommand) RequestClockFloor(tid);
	if (critical) {
		if (!IsCritical(tid)) {
			g_critical.push_back(tid);
		}
		LOGF("ThreadPlacement: critical thread %d (%.*s)\n", tid, static_cast<int>(name.size()), name.data());
		Apply(WantedMode(g_mode.load()));
	} else if (g_others_split) {
		SetAffinity(tid, GetCpus().fast_pair_count >= 2 ? GetCpus().fast_pair_rest : GetCpus().non_prime);
	} else if ((g_applied_mode & (kPin | kExclusive)) == (kPin | kExclusive)) {
		SetAffinity(tid, GetCpus().rest);
	}
}

void Poll(int64_t mode) {
	const auto now = NowNs();
	std::lock_guard lock(g_mutex);
	if (now < g_next_poll_ns) {
		return;
	}
	g_next_poll_ns = now + kPollNs;
	// No live value: back to the start value (a knob phase without cpu_place).
	g_mode.store(mode >= 0 && mode <= kModeBits ? static_cast<int>(mode) : StartMode());
	// Split mode only for the two-stage GPU thread (front + record thread).
	const int wanted = WantedMode(g_mode.load());
	// Exclusive placement is re-applied every poll: threads created since inherit their creator's set.
	// With pinning on, re-applied every poll: the fastest cores follow the thermal limits, and
	// threads created since inherit their creator's set.
	if (wanted != g_applied_mode || g_applied_critical != g_critical.size() ||
	    (wanted & (kPin | kSplit | kPreferPrime)) != 0) {
		Apply(wanted);
	}
}

void NotePipelined(bool pipelined) {
	g_pipelined.store(pipelined, std::memory_order_relaxed);
}

void ReportFrame(int64_t frame_ns) {
	if (frame_ns <= 0 || g_session.load(std::memory_order_relaxed) == nullptr) {
		return;
	}
	// Under the lock: a mode change may close the session meanwhile.
	std::lock_guard lock(g_mutex);
	if (auto* session = g_session.load(); session != nullptr) {
		(void)g_hint.report(session, frame_ns);
	}
}

int ParseMode(std::string_view text) {
	int value = -1;
	const auto [ptr, error] = std::from_chars(text.data(), text.data() + text.size(), value);
	return error == std::errc() && ptr == text.data() + text.size() && value >= 0 && value <= kModeBits ? value : -1;
}

int StartModeFrom(const char* value, bool android) {
	if (value == nullptr) {
		return android ? kAndroidDefaultMode : 0;
	}
	const int mode = ParseMode(value);
	return mode >= 0 ? mode : 0;
}

} // namespace Kernel::ThreadPlacement

#else

namespace Kernel::ThreadPlacement {

void RegisterCurrentThread(Role /*role*/, std::string_view /*name*/) {}
void Poll(int64_t /*mode*/) {}
void NotePipelined(bool /*pipelined*/) {}
void ReportFrame(int64_t /*frame_ns*/) {}

int ParseMode(std::string_view text) {
	int value = -1;
	const auto [ptr, error] = std::from_chars(text.data(), text.data() + text.size(), value);
	return error == std::errc() && ptr == text.data() + text.size() && value >= 0 && value <= kModeBits ? value : -1;
}

int StartModeFrom(const char* value, bool android) {
	if (value == nullptr) {
		return android ? kAndroidDefaultMode : 0;
	}
	const int mode = ParseMode(value);
	return mode >= 0 ? mode : 0;
}

} // namespace Kernel::ThreadPlacement

#endif
