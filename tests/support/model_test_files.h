#ifndef OPENINFER_TESTS_SUPPORT_MODEL_TEST_FILES_H_
#define OPENINFER_TESTS_SUPPORT_MODEL_TEST_FILES_H_

#include <gtest/gtest.h>
#include <stdlib.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"

namespace openinfer::model::testing {

// Read binary shards and text fixtures without translating line endings.
inline std::string ReadTestFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    ADD_FAILURE() << "Cannot open test file " << path;
    return {};
  }
  std::ostringstream contents;
  contents << in.rdbuf();
  EXPECT_FALSE(contents.bad()) << path;
  return std::move(contents).str();
}

// One tensor of a synthetic safetensors file.
struct TestTensor {
  std::string name;
  std::string dtype;
  std::vector<std::size_t> shape;
  std::string bytes;
};

// Serialises tensors as a safetensors file: offsets in order, the header
// padded with spaces to a multiple of 8 as the Python writer does.
inline std::string SafetensorsBytes(const std::vector<TestTensor>& tensors,
                                    std::string_view metadata = "") {
  std::string header = "{";
  if (!metadata.empty()) {
    absl::StrAppend(&header, "\"__metadata__\":", metadata);
  }
  std::size_t offset = 0;
  std::string data;
  for (const TestTensor& t : tensors) {
    if (header.size() > 1) {
      header += ",";
    }
    absl::StrAppend(&header, "\"", t.name, "\":{\"dtype\":\"", t.dtype,
                    "\",\"shape\":[", absl::StrJoin(t.shape, ","),
                    "],\"data_offsets\":[", offset, ",",
                    offset + t.bytes.size(), "]}");
    offset += t.bytes.size();
    data += t.bytes;
  }
  header += "}";
  while (header.size() % 8 != 0) {
    header += ' ';
  }
  std::string file(8, '\0');
  for (std::size_t i = 0; i < 8; ++i) {
    file[i] = static_cast<char>((header.size() >> (8 * i)) & 0xFF);
  }
  return file + header + data;
}

// `count` zero bytes for a tensor of that many bytes.
inline std::string Zeros(std::size_t count) { return std::string(count, '\0'); }

// A directory under TMPDIR, removed with its contents on destruction.
class TempDir {
 public:
  TempDir() {
    std::string pattern =
        (std::filesystem::temp_directory_path() / "openinfer-model-XXXXXX")
            .string();
    path_ = mkdtemp(pattern.data());
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] const std::filesystem::path& path() const { return path_; }

  // Writes `contents` to `name` inside the directory and returns its path.
  std::string Write(std::string_view name, std::string_view contents) const {
    const auto file = path_ / name;
    std::ofstream out(file, std::ios::binary);
    out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    return file.string();
  }

 private:
  std::filesystem::path path_;
};

}  // namespace openinfer::model::testing

#endif  // OPENINFER_TESTS_SUPPORT_MODEL_TEST_FILES_H_
