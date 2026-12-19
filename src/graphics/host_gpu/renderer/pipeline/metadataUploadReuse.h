#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace Libs::Graphics {

// An immutable stream slice remains protected by the ring's allocation tick.
// A hit never extends the life of a slice into a later command buffer.
// Adaptive backoff avoids paying memcmp + full Remember memcpy on stages whose
// metadata changes every draw.
class MetadataUploadReuse {
public:
    [[nodiscard]] bool Find(uint64_t tick, std::span<const uint32_t> words,
                            uint64_t& offset) {
        if (m_cooldown != 0) {
            --m_cooldown;
            return false;
        }
        if (tick != m_tick || words.size() != m_size || words.empty() ||
            words.front() != m_words[0] || words.back() != m_words[m_size - 1] ||
            !std::equal(words.begin(), words.end(), m_words.begin())) {
            if (++m_misses >= 32u) {
                m_misses = 0;
                m_cooldown = 256u;
            }
            return false;
        }
        m_misses = 0;
        offset = m_offset;
        return true;
    }

    void Remember(uint64_t tick, std::span<const uint32_t> words, uint64_t offset) {
        if (m_cooldown != 0 || words.empty() || words.size() > m_words.size()) return;
        std::copy(words.begin(), words.end(), m_words.begin());
        m_size = words.size();
        m_tick = tick;
        m_offset = offset;
    }

private:
    std::array<uint32_t, 256> m_words {};
    std::size_t m_size = 0;
    uint64_t m_tick = 0;
    uint64_t m_offset = 0;
    uint16_t m_misses = 0;
    uint16_t m_cooldown = 0;
};

} // namespace Libs::Graphics
