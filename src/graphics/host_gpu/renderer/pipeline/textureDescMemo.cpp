#include "graphics/host_gpu/renderer/pipeline/textureDescMemo.h"

namespace Libs::Graphics {

std::vector<TextureDescMemo::Slot>& TextureDescMemo::SlotsFor(const void* program, size_t count) {
	for (const auto& entry: m_mru) {
		if (entry.program == program && entry.slots != nullptr) {
			if (entry.slots->size() != count) {
				entry.slots->resize(count);
			}
			return *entry.slots;
		}
	}
	auto found = m_programs.find(program);
	if (found == m_programs.end()) {
		if (m_programs.size() >= MaxPrograms) {
			m_programs.clear();
			m_mru = {};
			m_mru_next = 0;
		}
		found = m_programs.emplace(program, std::vector<Slot>()).first;
	}
	if (found->second.size() != count) {
		found->second.resize(count);
	}
	m_mru[m_mru_next++ & 3u] = {program, &found->second};
	return found->second;
}

} // namespace Libs::Graphics
