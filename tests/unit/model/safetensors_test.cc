#include "openinfer/model/safetensors.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/status/status.h"
#include "absl/types/span.h"
#include "openinfer/base/bfloat16.h"
#include "openinfer/model/dtype.h"
#include "openinfer/model/tensor.h"
#include "support/model_test_files.h"

namespace openinfer::model {
namespace {

using testing::SafetensorsBytes;
using testing::TempDir;
using testing::TestTensor;
using testing::Zeros;

absl::Span<const std::byte> Bytes(std::string_view text) {
  return absl::MakeConstSpan(reinterpret_cast<const std::byte*>(text.data()),
                             text.size());
}

// Builds a file with an arbitrary header text and `data_bytes` of data.
std::string RawFile(std::string_view header, std::size_t data_bytes) {
  std::string file(8, '\0');
  for (std::size_t i = 0; i < 8; ++i) {
    file[i] = static_cast<char>((header.size() >> (8 * i)) & 0xFF);
  }
  return file + std::string(header) + Zeros(data_bytes);
}

void ExpectError(std::string_view file, std::string_view fragment) {
  const auto header = ParseSafetensorsHeader(Bytes(file));
  ASSERT_FALSE(header.ok());
  EXPECT_EQ(header.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(header.status().message().find(fragment), std::string_view::npos)
      << header.status().message();
}

TEST(SafetensorsTest, ParsesEntriesInOffsetOrder) {
  // Written b then a, so name order and offset order differ.
  const std::string file = SafetensorsBytes(
      {{"b", "BF16", {2, 2}, Zeros(8)}, {"a", "F32", {3}, Zeros(12)}},
      R"({"format":"pt"})");

  const auto header = ParseSafetensorsHeader(Bytes(file));

  ASSERT_TRUE(header.ok()) << header.status();
  ASSERT_EQ(header->tensors.size(), 2U);
  EXPECT_EQ(header->tensors[0].name, "b");
  EXPECT_EQ(header->tensors[0].dtype, SafetensorsDtype::kBF16);
  EXPECT_EQ(header->tensors[0].shape, (std::vector<std::size_t>{2, 2}));
  EXPECT_EQ(header->tensors[1].name, "a");
  EXPECT_EQ(header->tensors[1].begin, 8U);
  EXPECT_EQ(header->tensors[1].end, 20U);
  EXPECT_EQ(header->data_offset() % 8, 0U);
}

TEST(SafetensorsTest, AcceptsEmptyHeaderAndScalars) {
  EXPECT_TRUE(ParseSafetensorsHeader(Bytes(RawFile("{}", 0))).ok());
  const auto scalar = ParseSafetensorsHeader(
      Bytes(SafetensorsBytes({{"s", "U64", {}, Zeros(8)}})));
  ASSERT_TRUE(scalar.ok()) << scalar.status();
  EXPECT_TRUE(scalar->tensors[0].shape.empty());
}

TEST(SafetensorsTest, RejectsMalformedFiles) {
  ExpectError("1234567", "header too small");
  std::string huge(8, '\0');
  huge[4] = 1;  // 2^32 bytes
  ExpectError(huge, "header too large");
  ExpectError(RawFile("{}", 0).substr(0, 9), "invalid header length");
  ExpectError(RawFile("{\"a\xff\":1}", 0), "invalid UTF-8 in header");
  ExpectError(RawFile("{\"a\xed\xa0\x80\":1}", 0), "invalid UTF-8 in header");
  ExpectError(RawFile("{ not json", 0), "invalid JSON in header");
  ExpectError(RawFile("[1, 2]", 0), "invalid JSON in header");
  ExpectError(RawFile(R"({"t":{"dtype":"BF16","shape":[2]}})", 0),
              "missing field `data_offsets`");
  ExpectError(
      RawFile(R"({"t":{"dtype":"Q4","shape":[2],"data_offsets":[0,4]}})", 4),
      "unknown variant `Q4`");
  ExpectError(
      RawFile(R"({"t":{"dtype":"U8","shape":[-1],"data_offsets":[0,4]}})", 4),
      "invalid JSON in header");
  ExpectError(RawFile(R"({"__metadata__":{"a":1}})", 0), "__metadata__");
}

TEST(SafetensorsTest, RejectsBadOffsets) {
  ExpectError(
      RawFile(R"({"t":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}})", 6),
      "invalid offset for tensor `t`");
  ExpectError(RawFile(R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},)"
                      R"("b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}})",
                      6),
              "invalid offset for tensor `b`");
  ExpectError(
      RawFile(R"({"t":{"dtype":"U8","shape":[4],"data_offsets":[4,0]}})", 4),
      "invalid offset");
  ExpectError(
      RawFile(R"({"t":{"dtype":"U16","shape":[4],"data_offsets":[0,4]}})", 4),
      "invalid shape, data type, or offset for tensor");
  ExpectError(
      RawFile(R"({"t":{"dtype":"F4","shape":[3],"data_offsets":[0,2]}})", 2),
      "does not end up at a byte boundary");
  ExpectError(RawFile(R"({"t":{"dtype":"U8","shape":[4294967296,4294967296],)"
                      R"("data_offsets":[0,0]}})",
                      0),
              "overflow computing buffer size");
  ExpectError(
      RawFile(R"({"t":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})", 5),
      "incomplete metadata, file not fully covered");
}

TEST(SafetensorsTest, OpensFileAndReadsTypedData) {
  const TempDir dir;
  const base::BFloat16 one = base::BFloat16::FromFloat(1.0F);
  std::string bf16_bytes(4, '\0');
  const std::uint16_t bits = one.ToBits();
  bf16_bytes[0] = static_cast<char>(bits & 0xFF);
  bf16_bytes[1] = static_cast<char>(bits >> 8);
  const std::string path = dir.Write(
      "w.safetensors", SafetensorsBytes({{"w", "BF16", {2}, bf16_bytes},
                                         {"f", "F64", {1}, Zeros(8)}}));

  const auto tensors = OpenSafetensorsFile(path);

  ASSERT_TRUE(tensors.ok()) << tensors.status();
  ASSERT_EQ(tensors->size(), 2U);
  const Tensor& w = (*tensors)[0];
  EXPECT_EQ(w.name(), "w");
  EXPECT_EQ(w.byte_size(), 4U);
  EXPECT_EQ(w.shard()->path(), path);
  const auto data = w.Data<base::BFloat16>();
  ASSERT_TRUE(data.ok()) << data.status();
  ASSERT_EQ(data->size(), 2U);
  EXPECT_EQ((*data)[0].ToBits(), bits);
  EXPECT_EQ((*data)[1].ToBits(), 0);

  const auto wrong = w.Data<float>();
  EXPECT_EQ(
      wrong.status().message(),
      "expecting tensor of type Float32 but found tensor of type Bfloat16");
  const auto unsupported = (*tensors)[1].Data<std::uint64_t>();
  EXPECT_EQ(unsupported.status().message(),
            "unsupported safetensors dtype F64");
}

TEST(SafetensorsTest, ReportsPathOnErrors) {
  const TempDir dir;
  const std::string path = dir.Write("bad.safetensors", "short");

  const auto missing =
      OpenSafetensorsFile((dir.path() / "none.safetensors").string());
  const auto bad = OpenSafetensorsFile(path);

  EXPECT_EQ(missing.status().code(), absl::StatusCode::kNotFound);
  ASSERT_FALSE(bad.ok());
  EXPECT_NE(bad.status().message().find(path), std::string_view::npos);
  EXPECT_NE(bad.status().message().find("header too small"),
            std::string_view::npos);
}

TEST(SafetensorsTest, RejectsMisalignedTypedView) {
  const TempDir dir;
  // One byte of U8 data first puts the F32 tensor at an odd address.
  const std::string path = dir.Write(
      "m.safetensors", SafetensorsBytes({{"pad", "U8", {1}, Zeros(1)},
                                         {"f", "F32", {1}, Zeros(4)}}));
  const auto tensors = OpenSafetensorsFile(path);
  ASSERT_TRUE(tensors.ok()) << tensors.status();

  const auto data = (*tensors)[1].Data<float>();

  EXPECT_EQ(data.status().code(), absl::StatusCode::kInvalidArgument);
  EXPECT_NE(data.status().message().find("not aligned"),
            std::string_view::npos);
}

class CountingLock : public PageLock {
 public:
  explicit CountingLock(int* live) : live_(live) { ++*live_; }
  ~CountingLock() override { --*live_; }

 private:
  int* live_;
};

TEST(TensorTest, PageLocksShardOnceAndReleasesWithIt) {
  const TempDir dir;
  const std::string path = dir.Write(
      "p.safetensors", SafetensorsBytes({{"a", "U8", {4}, Zeros(4)},
                                         {"b", "U8", {4}, Zeros(4)}}));
  int live = 0;
  int calls = 0;
  std::size_t locked_size = 0;
  const PageLockFn lock = [&](absl::Span<const std::byte> data)
      -> absl::StatusOr<std::unique_ptr<PageLock>> {
    ++calls;
    locked_size = data.size();
    return std::make_unique<CountingLock>(&live);
  };
  {
    auto tensors = OpenSafetensorsFile(path);
    ASSERT_TRUE(tensors.ok()) << tensors.status();

    ASSERT_TRUE((*tensors)[0].EnsurePageLocked(lock).ok());
    ASSERT_TRUE((*tensors)[1].EnsurePageLocked(lock).ok());

    EXPECT_EQ(calls, 1);
    EXPECT_EQ(live, 1);
    EXPECT_EQ(locked_size, (*tensors)[0].shard()->data().size());
    EXPECT_TRUE((*tensors)[1].shard()->IsPageLocked());
  }
  EXPECT_EQ(live, 0);
}

TEST(TensorTest, PageLockFailureNamesShard) {
  const TempDir dir;
  const std::string path = dir.Write(
      "f.safetensors", SafetensorsBytes({{"a", "U8", {1}, Zeros(1)}}));
  auto tensors = OpenSafetensorsFile(path);
  ASSERT_TRUE(tensors.ok()) << tensors.status();

  const absl::Status status = (*tensors)[0].EnsurePageLocked(
      [](absl::Span<const std::byte>)
          -> absl::StatusOr<std::unique_ptr<PageLock>> {
        return absl::ResourceExhaustedError("no pinned memory");
      });

  EXPECT_EQ(status.code(), absl::StatusCode::kResourceExhausted);
  EXPECT_NE(status.message().find(path), std::string_view::npos);
  EXPECT_FALSE((*tensors)[0].shard()->IsPageLocked());
}

TEST(TensorTest, CopiesKeepShardMapped) {
  const TempDir dir;
  const std::string path =
      dir.Write("c.safetensors",
                SafetensorsBytes({{"a", "U8", {3}, std::string("xyz")}}));
  std::optional<Tensor> copy;
  {
    auto tensors = OpenSafetensorsFile(path);
    ASSERT_TRUE(tensors.ok()) << tensors.status();
    copy = (*tensors)[0];
  }

  const auto data = copy->Data<std::uint8_t>();

  ASSERT_TRUE(data.ok()) << data.status();
  EXPECT_EQ((*data)[2], 'z');
}

TEST(DTypeTest, MapsReferenceSetAndRejectsTheRest) {
  EXPECT_EQ(*ToDType(SafetensorsDtype::kBF16), config::DType::kBfloat16);
  EXPECT_EQ(*ToDType(SafetensorsDtype::kF8E4M3), config::DType::kFloat8E4M3);
  EXPECT_EQ(*ToDType(SafetensorsDtype::kU64), config::DType::kUint64);
  EXPECT_FALSE(ToDType(SafetensorsDtype::kI64).ok());
  EXPECT_FALSE(ToDType(SafetensorsDtype::kBool).ok());
  EXPECT_EQ(ParseSafetensorsDtype("F8_E4M3"), SafetensorsDtype::kF8E4M3);
  EXPECT_EQ(SafetensorsDtypeName(SafetensorsDtype::kF6E2M3), "F6_E2M3");
  EXPECT_EQ(BitSize(SafetensorsDtype::kF4), 4U);
}

}  // namespace
}  // namespace openinfer::model
