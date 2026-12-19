#pragma once
#include <array>
#include <cstdint>

namespace Libs::Graphics::ShaderRecompiler::IR {

// A bounded admission filter, NOT an equivalence key. A hash collision can
// admit an extra walk but can never permit reuse of an incorrect snapshot.
// Once the exact memo is full, do not evict a useful entry for a key seen once.
// Only a measured native-snapshot source with no reusable entries may
// avoid logging another known-uncacheable walk. Periodically retry admission.
class NativeMemoBackoff {
public:
    bool Skip(bool scoped,bool empty) {
        if(!scoped || !empty) {Reset();return false;}
        if(!remaining)return false;
        --remaining;return true;
    }
    void Observe(bool scoped,bool empty,bool native) {
        if(!scoped || !empty || !native) {Reset();return;}
        if(++streak==4){remaining=128;streak=0;}
    }
    void Reset(){streak=remaining=0;}
private:
    uint32_t streak=0,remaining=0;
};
class ExactMemoAdmission {
public:
    bool Observe(uint64_t hash) {
        const auto i = static_cast<unsigned>((hash ^ (hash >> 32u)) & 255u);
        const uint64_t bit = uint64_t{1} << (i & 63u);
        auto& word = m_valid[i >> 6u];
        const bool seen = (word & bit) != 0 && m_recent[i] == hash;
        m_recent[i] = hash;
        word |= bit;
        return seen;
    }
    // UFC's local exact memo can also avoid collecting one-off keys before
    // filling eight slots, but only after a complete zero-hit active window.
    // Existing hits, comparisons and direct materialization remain unchanged.
    void FinishWindow(bool local_exact, uint32_t hits) {
        if (!local_exact || hits >= 16) m_cold_local = false;
        else if (hits == 0) m_cold_local = true;
    }
    bool RequireRepeat(bool local_exact, bool full) const {
        return full || (local_exact && m_cold_local);
    }
    void Reset() { m_valid.fill(0); }
    void ResetPolicy() { Reset(); m_cold_local = false; }
private:
    std::array<uint64_t, 256> m_recent{};
    std::array<uint64_t, 4> m_valid{};
    bool m_cold_local = false;
};

} // namespace Libs::Graphics::ShaderRecompiler::IR
