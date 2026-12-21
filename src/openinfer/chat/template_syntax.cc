#include "openinfer/chat/template_syntax.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"

namespace openinfer::chat::internal {
namespace {

struct Token {
  std::size_t pos;
  std::string_view text;
};

// Keep quoted literals opaque, including escaped quotes and tag delimiters.
std::size_t TokenEnd(std::string_view source, std::size_t pos) {
  const char ch = source[pos++];
  if (ch == '\'' || ch == '"') {
    while (pos < source.size()) {
      const char next = source[pos++];
      if (next == ch) {
        break;
      }
      if (next == '\\' && pos < source.size()) {
        ++pos;
      }
    }
  } else if (absl::ascii_isalpha(static_cast<unsigned char>(ch)) || ch == '_') {
    while (pos < source.size() &&
           (absl::ascii_isalnum(static_cast<unsigned char>(source[pos])) ||
            source[pos] == '_')) {
      ++pos;
    }
  }
  return pos;
}

bool TrimMarker(char ch) { return ch == '-' || ch == '~'; }

// Collect only the tokens of one tag. Leave malformed tags to minja.
std::size_t ReadTag(std::string_view source, std::size_t pos,
                    std::string_view close, std::vector<Token>& tokens) {
  int depth = 0;
  while (pos < source.size()) {
    if (depth == 0 && source.substr(pos).starts_with(close)) {
      return pos;
    }
    const auto end = TokenEnd(source, pos);
    if (!absl::ascii_isspace(static_cast<unsigned char>(source[pos]))) {
      tokens.push_back({pos, source.substr(pos, end - pos)});
    }
    if (source[pos] == '{') {
      ++depth;
    } else if (source[pos] == '}') {
      --depth;
    }
    pos = end;
  }
  return std::string_view::npos;
}

// For a simple name, minijinja distinguishes a binding to none from a
// missing variable. Member lookups retain minja's ordinary value check.
std::size_t DefinedTest(const std::vector<Token>& tokens, std::size_t i) {
  const auto first = tokens[i].text.front();
  if ((!absl::ascii_isalpha(static_cast<unsigned char>(first)) &&
       first != '_') ||
      (i != 0 && tokens[i - 1].text == ".") || i + 2 >= tokens.size() ||
      tokens[i + 1].text != "is") {
    return 0;
  }
  const auto end = i + (tokens[i + 2].text == "not" ? 3 : 2);
  return end < tokens.size() && tokens[end].text == "defined" ? end : 0;
}

// Display each side of a simple concatenation before minja can convert
// booleans to Python's True/False. Keep conditional expressions intact.
void AppendCode(std::string& out, std::string_view source, std::size_t start,
                std::size_t end, const std::vector<Token>& tokens, bool qwen,
                bool output) {
  const bool split_concat =
      output && std::ranges::none_of(tokens, [](const Token& token) {
        return token.text == "if" || token.text == "else";
      });
  std::vector<bool> calls;
  int depth = 0;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const auto& [pos, word] = tokens[i];
    if (word == "[" || word == "{") {
      ++depth;
    } else if (word == "]" || word == "}") {
      --depth;
    }
    if (word == "~" && split_concat && depth == 0 && calls.empty()) {
      out.append(source.substr(start, pos - start));
      out.append(") ~ __oi_display(");
      start = pos + 1;
    } else if (const auto last = DefinedTest(tokens, i)) {
      out.append(source.substr(start, pos - start));
      if (last == i + 3) {
        out.append("not ");
      }
      absl::StrAppend(&out, "__oi_defined('", word, "')");
      start = tokens[last].pos + tokens[last].text.size();
      // Keep diagnostics on the original line for multi-line tests.
      out.append(static_cast<std::size_t>(
                     std::ranges::count(source.substr(pos, start - pos), '\n')),
                 '\n');
      i = last;
    } else if (word == "(") {
      // Infire's map.get callback consumes only the key. Keep evaluation
      // of both arguments and pass just the key to minja's map method.
      const bool get = !qwen && i >= 2 && tokens[i - 2].text == "." &&
                       tokens[i - 1].text == "get";
      calls.push_back(get);
      if (get) {
        out.append(source.substr(start, pos + 1 - start));
        out.append("__oi_key(");
        start = pos + 1;
      }
    } else if (word == ")" && !calls.empty()) {
      if (calls.back()) {
        out.append(source.substr(start, pos - start));
        out.push_back(')');
        start = pos;
      }
      calls.pop_back();
    }
  }
  out.append(source.substr(start, end - start));
}

}  // namespace

std::string NormalizeTemplate(std::string_view source, bool qwen) {
  std::string out;
  std::vector<Token> tokens;
  std::size_t start = 0;
  for (auto pos = source.find('{'); pos != std::string_view::npos;
       pos = source.find('{', pos)) {
    const auto tag = source.substr(pos, 2);
    if (tag == "{#") {
      pos = source.find("#}", pos + 2);
      if (pos == std::string_view::npos) {
        break;
      }
      pos += 2;
      continue;
    }
    if (tag != "{{" && tag != "{%") {
      ++pos;
      continue;
    }
    const bool output = tag == "{{";
    pos += 2;
    if (pos < source.size() && TrimMarker(source[pos])) {
      ++pos;
    }
    tokens.clear();
    const auto close = ReadTag(source, pos, output ? "}}" : "%}", tokens);
    if (close == std::string_view::npos) {
      break;
    }
    auto end = close;
    if (end > pos && TrimMarker(source[end - 1])) {
      --end;
      tokens.pop_back();
    }
    out.append(source.substr(start, pos - start));
    if (output && !tokens.empty()) {
      out.append("__oi_display(");
    }
    AppendCode(out, source, pos, end, tokens, qwen, output);
    if (output && !tokens.empty()) {
      out.push_back(')');
    }
    start = end;
    pos = close + 2;
  }
  out.append(source.substr(start));
  return out;
}

}  // namespace openinfer::chat::internal
