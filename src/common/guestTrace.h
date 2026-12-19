#pragma once
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace Common::GuestTrace {
// Observation only. The legacy Demon trace variable remains accepted without
// enabling any of that title's clock, idle-backoff or frame-order policies.
inline std::atomic<int8_t> g_enabled {-1};
[[gnu::noinline]] inline bool InitEnabled() {
    const auto on = [](const char* name) {
        const char* value = std::getenv(name);
        return value && std::string_view(value) == "1";
    };
    const bool enabled = on("KYTY_GUEST_FRAME_TRACE") || on("KYTY_DS_FRAME_TRACE");
    g_enabled.store(enabled ? 1 : 0, std::memory_order_relaxed);
    return enabled;
}
inline bool Enabled() noexcept {
    const int8_t cached = g_enabled.load(std::memory_order_relaxed);
    if (cached >= 0) [[likely]] return cached != 0;
    return InitEnabled();
}
}
