#ifndef KYTY_COMMON_UNIQUEFUNCTION_H_
#define KYTY_COMMON_UNIQUEFUNCTION_H_

#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace Common {

template <typename Result, typename... Args>
class UniqueFunction {
	static constexpr std::size_t kInlineBytes = 160;
	static constexpr std::size_t kInlineAlign = alignof(std::max_align_t);

	struct Ops {
		Result (*invoke)(void*, Args&&...);
		void (*move_to)(void* dst, void* src) noexcept;
		void (*destroy)(void*) noexcept;
	};

	template <typename F>
	static constexpr bool kFitsInline =
	    sizeof(F) <= kInlineBytes && alignof(F) <= kInlineAlign &&
	    std::is_nothrow_move_constructible_v<F>;

	template <typename F>
	static const Ops* InlineOps() noexcept {
		static constexpr Ops ops {
		    [](void* storage, Args&&... args) -> Result {
			    return (*std::launder(reinterpret_cast<F*>(storage)))(std::forward<Args>(args)...);
		    },
		    [](void* dst, void* src) noexcept {
			    auto* s = std::launder(reinterpret_cast<F*>(src));
			    std::construct_at(reinterpret_cast<F*>(dst), std::move(*s));
			    std::destroy_at(s);
		    },
		    [](void* storage) noexcept {
			    std::destroy_at(std::launder(reinterpret_cast<F*>(storage)));
		    },
		};
		return &ops;
	}

	template <typename F>
	static const Ops* HeapOps() noexcept {
		static constexpr Ops ops {
		    [](void* storage, Args&&... args) -> Result {
			    F* ptr = nullptr;
			    std::memcpy(&ptr, storage, sizeof(ptr));
			    return (*ptr)(std::forward<Args>(args)...);
		    },
		    [](void* dst, void* src) noexcept {
			    std::memcpy(dst, src, sizeof(F*));
		    },
		    [](void* storage) noexcept {
			    F* ptr = nullptr;
			    std::memcpy(&ptr, storage, sizeof(ptr));
			    delete ptr;
		    },
		};
		return &ops;
	}

public:
	UniqueFunction() noexcept = default;
	UniqueFunction(std::nullptr_t) noexcept {}

	template <typename Function,
	          typename Decayed = std::decay_t<Function>,
	          std::enable_if_t<!std::is_same_v<Decayed, UniqueFunction> &&
	                           !std::is_same_v<Decayed, std::nullptr_t>,
	                           int> = 0>
	UniqueFunction(Function&& function) {
		if constexpr (kFitsInline<Decayed>) {
			std::construct_at(reinterpret_cast<Decayed*>(m_storage),
			                  std::forward<Function>(function));
			m_ops = InlineOps<Decayed>();
		} else {
			auto* ptr = new Decayed(std::forward<Function>(function));
			std::memcpy(m_storage, &ptr, sizeof(ptr));
			m_ops = HeapOps<Decayed>();
		}
	}

	UniqueFunction(UniqueFunction&& other) noexcept {
		if (other.m_ops != nullptr) {
			other.m_ops->move_to(m_storage, other.m_storage);
			m_ops       = other.m_ops;
			other.m_ops = nullptr;
		}
	}

	UniqueFunction& operator=(UniqueFunction&& other) noexcept {
		if (this != &other) {
			Reset();
			if (other.m_ops != nullptr) {
				other.m_ops->move_to(m_storage, other.m_storage);
				m_ops       = other.m_ops;
				other.m_ops = nullptr;
			}
		}
		return *this;
	}

	UniqueFunction& operator=(std::nullptr_t) noexcept {
		Reset();
		return *this;
	}

	~UniqueFunction() { Reset(); }

	UniqueFunction(const UniqueFunction&)            = delete;
	UniqueFunction& operator=(const UniqueFunction&) = delete;

	Result operator()(Args... args) const {
		return m_ops->invoke(m_storage, std::forward<Args>(args)...);
	}

	explicit operator bool() const noexcept { return m_ops != nullptr; }

private:
	void Reset() noexcept {
		if (m_ops != nullptr) {
			m_ops->destroy(m_storage);
			m_ops = nullptr;
		}
	}

	const Ops*                                 m_ops = nullptr;
	alignas(kInlineAlign) mutable std::byte    m_storage[kInlineBytes];
};

} // namespace Common

#endif // KYTY_COMMON_UNIQUEFUNCTION_H_
