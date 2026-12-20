#include "openinfer/base/mmap_file.h"

#include <gtest/gtest.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"

namespace openinfer::base {
namespace {

namespace fs = std::filesystem;

using Options = MmapFile::Options;

// Releases on the calling thread, so a test sees the mapping gone as soon as
// the object is destroyed.
Options Synchronous() {
  Options options;
  options.background_unmap = false;
  return options;
}

std::size_t PageSize() {
  return static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
}

// A file under a directory of its own. Both go away with the object.
class TempFile {
 public:
  // Stores `contents` in the temp filesystem.
  static TempFile Written(std::string_view contents) {
    TempFile file(
        FreshDirectory("openinfer_mmap_file_test_", fs::temp_directory_path()));
    std::error_code error;
    fs::create_directories(file.path_.parent_path(), error);
    std::ofstream out(file.path_, std::ios::binary | std::ios::trunc);
    out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    EXPECT_TRUE(out.good()) << file.path_;
    return file;
  }

  // A file of `size` bytes under `base` whose last byte is the only one
  // stored: however large, it takes no space. Nullopt when the directory or
  // the file cannot be created.
  static std::optional<TempFile> Sparse(const fs::path& base,
                                        std::size_t size) {
    std::error_code error;
    const fs::path file_path =
        FreshDirectory("openinfer_mmap_file_test_", base);
    if (!fs::create_directories(file_path.parent_path(), error) || error) {
      return std::nullopt;
    }
    TempFile file(file_path);
    std::ofstream out(file.path_, std::ios::binary | std::ios::trunc);
    out.seekp(static_cast<std::streamoff>(size) - 1);
    out.put('\0');
    out.close();
    if (!out.good()) {
      return std::nullopt;
    }
    return file;
  }

  TempFile(TempFile&& other) noexcept : path_(std::move(other.path_)) {
    other.path_.clear();
  }
  TempFile& operator=(TempFile&&) noexcept = delete;
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
  ~TempFile() {
    std::error_code ignored;
    if (!path_.empty()) {
      fs::remove(path_, ignored);
      fs::remove(path_.parent_path(), ignored);
    }
  }

  [[nodiscard]] std::string path() const { return path_.string(); }

 private:
  explicit TempFile(fs::path path) : path_(std::move(path)) {}

  // The path of a file in a directory that does not exist yet. GoogleTest
  // runs a binary's cases one at a time, so a plain counter keeps them
  // apart.
  [[nodiscard]] static fs::path FreshDirectory(std::string_view prefix,
                                               const fs::path& base) {
    static int counter = 0;
    return base / absl::StrCat(prefix, getpid(), "_", counter++) / "file.bin";
  }

  fs::path path_;
};

// The page-aligned start of a mapping, as the number /proc reports it.
std::uintptr_t AddressOf(const MmapFile& file) {
  return reinterpret_cast<std::uintptr_t>(  // NOLINT
      file.data().data());
}

// Whether a page belongs to a mapping; `address` must be page-aligned.
// mincore only consults the page tables, so this is safe either way.
bool IsMapped(std::uintptr_t address) {
  unsigned char resident = 0;
  return mincore(reinterpret_cast<void*>(address), PageSize(),  // NOLINT
                 &resident) == 0;
}

// Whether `condition` holds within a generous deadline, polled every
// millisecond.
template <typename Condition>
bool Eventually(const Condition& condition) {
  for (int i = 0; i < 10'000 && !condition(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return condition();
}

// Whether a thread of this process carries `name`, as /proc shows it.
bool HasThreadNamed(std::string_view name) {
  std::error_code error;
  for (const auto& task : fs::directory_iterator("/proc/self/task", error)) {
    std::ifstream comm(task.path() / "comm");
    std::string thread_name;
    if (std::getline(comm, thread_name) && thread_name == name) {
      return true;
    }
  }
  return false;
}

// A sparse file of `size` bytes on tmpfs. Nullopt when /dev/shm is missing,
// nearly full (a kernel that does not share its zero page stores up to a
// page per read of the test) or takes no file.
std::optional<TempFile> SparseFileOnTmpfs(std::size_t size) {
  const fs::path shm("/dev/shm");
  std::error_code error;
  const auto space = fs::space(shm, error);
  if (error || space.available < (std::uintmax_t{64} << 20)) {
    return std::nullopt;
  }
  return TempFile::Sparse(shm, size);
}

// The sum of one byte every 2 MiB of the mapping. Each read it needs faults
// costs a page table and nothing else on a sparse tmpfs file.
unsigned SumOneByteEvery2MiB(const MmapFile& mapping) {
  unsigned sum = 0;
  for (std::size_t offset = 0; offset < mapping.size();
       offset += std::size_t{2} << 20) {
    sum += static_cast<unsigned>(mapping.data()[offset]);
  }
  return sum;
}

// The /proc/self/smaps block of the mapping that contains `address`: its
// header line, then the key/value lines up to the blank line.
std::string SmapsBlock(std::uintptr_t address) {
  std::ifstream smaps("/proc/self/smaps");
  std::string block;
  std::string line;
  while (std::getline(smaps, line)) {
    const std::vector<std::string> fields =
        absl::StrSplit(line, ' ', absl::SkipEmpty());
    const bool is_header =
        fields.size() >= 5 && fields[0].contains('-') &&
        fields[0].find_first_not_of("0123456789abcdef-") == std::string::npos;
    if (is_header) {
      if (!block.empty()) {
        break;  // The next mapping starts, so the block is complete.
      }
      const std::size_t dash = fields[0].find('-');
      const auto begin = std::stoull(fields[0].substr(0, dash), nullptr, 16);
      const auto end = std::stoull(fields[0].substr(dash + 1), nullptr, 16);
      if (begin <= address && address < end) {
        block = line;
      }
    } else if (!block.empty()) {
      absl::StrAppend(&block, "\n", line);
    }
  }
  return block;
}

// Whether the kernel notes a huge-page advice on the mapping at `address`:
// /proc/self/smaps lists it as `hg` among the mapping's `VmFlags`.
bool HugePagesAdvised(std::uintptr_t address) {
  const auto lines = absl::StrSplit(SmapsBlock(address), '\n');
  return absl::c_any_of(lines, [&](std::string_view line) {
    return absl::StartsWith(line, "VmFlags:") &&
           absl::c_linear_search(absl::StrSplit(line, ' ', absl::SkipEmpty()),
                                 "hg");
  });
}

bool KernelHasTransparentHugePages() {
  return fs::exists("/sys/kernel/mm/transparent_hugepage");
}

std::string Pattern(std::size_t size) {
  std::string contents(size, '\0');
  for (std::size_t i = 0; i < size; ++i) {
    contents[i] = static_cast<char>((i * 7 + 3) & 0x7f);
  }
  return contents;
}

void ExpectBytes(const MmapFile& file, std::string_view expected) {
  ASSERT_EQ(file.size(), expected.size());
  EXPECT_TRUE(
      std::ranges::equal(file.data(), std::as_bytes(std::span{expected})));
}

TEST(MmapFileTest, MapsTheWholeFile) {
  const std::string contents = Pattern(3 * PageSize() + 17);
  const TempFile file = TempFile::Written(contents);

  const auto mapped = MmapFile::Open(file.path(), Synchronous());

  ASSERT_TRUE(mapped.ok()) << mapped.status();
  ExpectBytes(*mapped, contents);
}

TEST(MmapFileTest, MappingIsSharedAndReadOnly) {
  const TempFile file = TempFile::Written("shared");
  const auto mapped = MmapFile::Open(file.path(), Synchronous());
  ASSERT_TRUE(mapped.ok()) << mapped.status();

  // The block's first line: range, permissions, offset, device, inode, path.
  const std::string block = SmapsBlock(AddressOf(*mapped));
  const std::string header = std::string(
      block.data(),
      block.find('\n') == std::string::npos ? block.size() : block.find('\n'));
  const std::vector<std::string> fields =
      absl::StrSplit(header, ' ', absl::SkipEmpty());

  ASSERT_GE(fields.size(), 5U);
  EXPECT_EQ(fields[1], "r--s");
  EXPECT_EQ(fields.back(), file.path());
}

TEST(MmapFileTest, StartAddressIsPageAligned) {
  const TempFile file = TempFile::Written("aligned");
  const auto mapped = MmapFile::Open(file.path(), Synchronous());
  ASSERT_TRUE(mapped.ok()) << mapped.status();

  EXPECT_EQ(AddressOf(*mapped) % PageSize(), 0U);
}

TEST(MmapFileTest, EmptyFileMapsToAnEmptySpan) {
  const TempFile file = TempFile::Written("");
  const auto mapped = MmapFile::Open(file.path(), Synchronous());
  ASSERT_TRUE(mapped.ok()) << mapped.status();

  EXPECT_EQ(mapped->size(), 0U);
  EXPECT_TRUE(mapped->data().empty());
}

TEST(MmapFileTest, MissingFileIsNotFound) {
  const std::string path =
      (fs::temp_directory_path() /
       absl::StrCat("openinfer_mmap_file_test_missing_", getpid()))
          .string();

  const auto mapped = MmapFile::Open(path, Synchronous());

  ASSERT_FALSE(mapped.ok());
  EXPECT_EQ(mapped.status().code(), absl::StatusCode::kNotFound);
  EXPECT_EQ(
      mapped.status().message(),
      absl::ErrnoToStatus(ENOENT, absl::StrCat("opening ", path)).message());
}

TEST(MmapFileTest, DirectoryIsNotAMappableFile) {
  const std::string path = fs::temp_directory_path().string();

  const auto mapped = MmapFile::Open(path, Synchronous());

  ASSERT_FALSE(mapped.ok());
  EXPECT_EQ(mapped.status().code(), absl::StatusCode::kNotFound);
  EXPECT_EQ(
      mapped.status().message(),
      absl::ErrnoToStatus(ENODEV, absl::StrCat("mapping ", path)).message());
}

TEST(MmapFileTest, DescriptorIsClosedOnceTheMappingExists) {
  const TempFile file = TempFile::Written("descriptor");
  const std::size_t before = static_cast<std::size_t>(
      std::ranges::distance(fs::directory_iterator("/proc/self/fd")));

  std::vector<MmapFile> mappings;
  for (int i = 0; i < 16; ++i) {
    auto mapped = MmapFile::Open(file.path(), Synchronous());
    ASSERT_TRUE(mapped.ok()) << mapped.status();
    mappings.push_back(std::move(*mapped));
  }
  const std::size_t after = static_cast<std::size_t>(
      std::ranges::distance(fs::directory_iterator("/proc/self/fd")));

  EXPECT_EQ(after, before);
}

TEST(MmapFileTest, MoveLeavesTheSourceEmpty) {
  const std::string contents = Pattern(PageSize() + 5);
  const TempFile file = TempFile::Written(contents);
  auto source = MmapFile::Open(file.path(), Synchronous());
  ASSERT_TRUE(source.ok()) << source.status();
  const std::uintptr_t address = AddressOf(*source);

  const MmapFile target = std::move(*source);

  EXPECT_EQ(source->data().data(), nullptr);
  EXPECT_EQ(source->size(), 0U);
  EXPECT_EQ(AddressOf(target), address);
  ExpectBytes(target, contents);
}

TEST(MmapFileTest, DestroyingAMovedFromObjectKeepsTheMapping) {
  const TempFile file = TempFile::Written("moved-from");
  auto opened = MmapFile::Open(file.path(), Synchronous());
  ASSERT_TRUE(opened.ok()) << opened.status();
  std::optional<MmapFile> mapping = std::move(*opened);
  const std::uintptr_t address = AddressOf(*mapping);
  const MmapFile target = std::move(*mapping);
  mapping.reset();

  EXPECT_TRUE(IsMapped(address));
  EXPECT_EQ(target.data()[0], std::byte{'m'});
}

TEST(MmapFileTest, MoveAssignmentReleasesThePreviousMapping) {
  const TempFile kept_file = TempFile::Written("kept");
  const TempFile replaced_file = TempFile::Written("replaced");
  auto kept = MmapFile::Open(kept_file.path(), Synchronous());
  auto replaced = MmapFile::Open(replaced_file.path(), Synchronous());
  ASSERT_TRUE(kept.ok()) << kept.status();
  ASSERT_TRUE(replaced.ok()) << replaced.status();
  const std::uintptr_t replaced_address = AddressOf(*replaced);

  replaced = std::move(*kept);

  EXPECT_FALSE(IsMapped(replaced_address));
  EXPECT_EQ(kept->data().data(), nullptr);
  ExpectBytes(*replaced, "kept");
}

TEST(MmapFileTest, SelfMoveAssignmentKeepsTheMapping) {
  const TempFile file = TempFile::Written("self");
  auto mapping = MmapFile::Open(file.path(), Synchronous());
  ASSERT_TRUE(mapping.ok()) << mapping.status();
  const std::uintptr_t address = AddressOf(*mapping);

  // The alias hides the identity from the compiler; the misuse is the point.
  // NOLINTNEXTLINE(bugprone-use-after-move)
  MmapFile& alias = *mapping;
  *mapping = std::move(alias);

  EXPECT_EQ(AddressOf(*mapping), address);
  EXPECT_EQ(mapping->size(), 4U);
  EXPECT_EQ(mapping->data()[0], std::byte{'s'});
}

TEST(MmapFileTest, DestructorUnmapsBeforeReturning) {
  const TempFile file = TempFile::Written("synchronous");
  auto opened = MmapFile::Open(file.path(), Synchronous());
  ASSERT_TRUE(opened.ok()) << opened.status();
  std::optional<MmapFile> mapping = std::move(*opened);
  const std::uintptr_t address = AddressOf(*mapping);
  ASSERT_TRUE(IsMapped(address));

  mapping.reset();

  EXPECT_FALSE(IsMapped(address));
  EXPECT_FALSE(HasThreadNamed(MmapFile::kUnmapThreadName));
}

TEST(MmapFileTest, BackgroundUnmapOutlivesTheDestructorOnAnotherThread) {
  // Reading one byte every 2 MiB of a sparse file on tmpfs costs a page
  // table per read and nothing else: the file's holes read as zeroes straight
  // from the kernel's zero page. Releasing four thousand page tables keeps a
  // thread busy for milliseconds, far longer than the destructor needs to
  // return, at a memory cost of a few MiB.
  const auto file = SparseFileOnTmpfs(std::size_t{8} << 30);
  if (!file.has_value()) {
    GTEST_SKIP() << "/dev/shm is missing, too small or not writable";
  }
  auto opened = MmapFile::Open(file->path());
  ASSERT_TRUE(opened.ok()) << opened.status();
  std::optional<MmapFile> mapping = std::move(*opened);
  const std::uintptr_t address = AddressOf(*mapping);

  EXPECT_EQ(SumOneByteEvery2MiB(*mapping), 0U)
      << "a sparse file reads as zeroes";
  ASSERT_FALSE(HasThreadNamed(MmapFile::kUnmapThreadName));

  mapping.reset();

  // The destructor returned, but the thread it started is still releasing
  // the mapping.
  EXPECT_TRUE(HasThreadNamed(MmapFile::kUnmapThreadName));
  EXPECT_TRUE(Eventually([&] { return !IsMapped(address); }));
  EXPECT_TRUE(
      Eventually([] { return !HasThreadNamed(MmapFile::kUnmapThreadName); }));
}

TEST(MmapFileTest, HugePageAdviceIsOffByDefault) {
  if (!KernelHasTransparentHugePages()) {
    GTEST_SKIP() << "the kernel has no transparent huge pages";
  }
  const TempFile file = TempFile::Written(Pattern(2 * PageSize()));

  const auto mapped = MmapFile::Open(file.path(), Synchronous());

  ASSERT_TRUE(mapped.ok()) << mapped.status();
  EXPECT_FALSE(HugePagesAdvised(AddressOf(*mapped)));
}

TEST(MmapFileTest, HugePageAdviceMarksTheMappingAndKeepsTheBytes) {
  if (!KernelHasTransparentHugePages()) {
    GTEST_SKIP() << "the kernel has no transparent huge pages";
  }
  const std::string contents = Pattern(2 * PageSize() + 1);
  const TempFile file = TempFile::Written(contents);
  Options options = Synchronous();
  options.huge_pages = true;

  const auto mapped = MmapFile::Open(file.path(), options);

  ASSERT_TRUE(mapped.ok()) << mapped.status();
  EXPECT_TRUE(HugePagesAdvised(AddressOf(*mapped)));
  ExpectBytes(*mapped, contents);
}

}  // namespace
}  // namespace openinfer::base
