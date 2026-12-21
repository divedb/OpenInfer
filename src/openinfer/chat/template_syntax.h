#ifndef OPENINFER_CHAT_TEMPLATE_SYNTAX_H_
#define OPENINFER_CHAT_TEMPLATE_SYNTAX_H_

#include <string>
#include <string_view>

namespace openinfer::chat::internal {

// Translate the supported Jinja expressions that have no minja callback.
// This runs once at template creation, before any request values are bound.
std::string NormalizeTemplate(std::string_view source, bool qwen);

}  // namespace openinfer::chat::internal

#endif  // OPENINFER_CHAT_TEMPLATE_SYNTAX_H_
