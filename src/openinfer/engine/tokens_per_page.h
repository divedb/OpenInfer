#ifndef OPENINFER_ENGINE_TOKENS_PER_PAGE_H_
#define OPENINFER_ENGINE_TOKENS_PER_PAGE_H_

#include <cstddef>

namespace openinfer::engine {

/// \brief KV cache tokens stored per page.
inline constexpr std::size_t kTokensPerPage = 64;

}  // namespace openinfer::engine

#endif  // OPENINFER_ENGINE_TOKENS_PER_PAGE_H_
