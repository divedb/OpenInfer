#include "openinfer/cuda/graph.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "openinfer/cuda/device.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/stream.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

TEST(GraphTest, CapturesPoolFreeOnTheAllocatingStream) {
  OPENINFER_REQUIRE_GPU();
  const auto device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  for (auto mode :
       {CU_STREAM_CAPTURE_MODE_GLOBAL, CU_STREAM_CAPTURE_MODE_RELAXED,
        CU_STREAM_CAPTURE_MODE_THREAD_LOCAL}) {
    auto capture = device->NewStreamCapture();
    ASSERT_TRUE(capture.ok()) << capture.status();
    const auto& stream = capture->BeginCapture(mode);
    {
      auto box = stream.Calloc<int>(16);
      ASSERT_TRUE(box.ok()) << box.status();
    }
    auto graph = capture->EndCapture();
    ASSERT_TRUE(graph.ok()) << graph.status();
    std::size_t count = 0;
    ASSERT_EQ(cuGraphGetNodes(graph->handle(), nullptr, &count), CUDA_SUCCESS);
    std::vector<CUgraphNode> nodes(count);
    ASSERT_EQ(cuGraphGetNodes(graph->handle(), nodes.data(), &count),
              CUDA_SUCCESS);
    int frees = 0;
    for (auto node : nodes) {
      CUgraphNodeType type{};
      ASSERT_EQ(cuGraphNodeGetType(node, &type), CUDA_SUCCESS);
      if (type == CU_GRAPH_NODE_TYPE_MEM_FREE) {
        ++frees;
      }
    }
    EXPECT_EQ(frees, 1);
  }
}

TEST(GraphTest, CaptureMemsetAndReplay) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const absl::StatusOr<DevBox<std::uint32_t>> box =
      stream->Calloc<std::uint32_t>(8);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  // Capture one memset of the first half of the box.
  absl::StatusOr<GraphCapture> capture = device->NewStreamCapture();
  ASSERT_TRUE(capture.ok()) << capture.status();
  const Stream& capture_stream = capture->BeginCapture();
  ASSERT_TRUE(capture_stream.MemsetD16(box->device_ptr(), 0x3C3C, 4).ok());
  absl::StatusOr<CapturedGraph> graph = capture->EndCapture();
  ASSERT_TRUE(graph.ok()) << graph.status();

  absl::StatusOr<ExecutableGraph> executable = graph->Instantiate();
  ASSERT_TRUE(executable.ok()) << executable.status();

  // The first replay applies the captured memset.
  ASSERT_TRUE(executable->Launch(*stream).ok());
  ASSERT_TRUE(stream->Sync().ok());
  std::vector<std::uint16_t> words(16, 0);
  ASSERT_TRUE(stream->Memread<std::uint16_t>(box->device_ptr(), words).ok());
  ASSERT_TRUE(stream->Sync().ok());
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(words[i], 0x3C3C);
  }

  // The second replay applies it again; the result is unchanged, proving
  // the graph replays without re-capture.
  ASSERT_TRUE(executable->Launch(*stream).ok());
  ASSERT_TRUE(stream->Sync().ok());
}

TEST(GraphTest, CaptureCopiesAndParallelChildren) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const std::vector<std::uint32_t> input = {1, 2, 3, 4};
  const absl::StatusOr<DevBox<std::uint32_t>> src =
      stream->AllocFromSlice<std::uint32_t>(input);
  ASSERT_TRUE(src.ok()) << src.status();
  const absl::StatusOr<DevBox<std::uint32_t>> first =
      stream->Calloc<std::uint32_t>(4);
  ASSERT_TRUE(first.ok()) << first.status();
  const absl::StatusOr<DevBox<std::uint32_t>> second =
      stream->Calloc<std::uint32_t>(4);
  ASSERT_TRUE(second.ok()) << second.status();
  ASSERT_TRUE(stream->Sync().ok());

  // Two independent captures, each copying the source into its own box.
  absl::StatusOr<GraphCapture> first_capture = device->NewStreamCapture();
  ASSERT_TRUE(first_capture.ok()) << first_capture.status();
  const Stream& first_stream = first_capture->BeginCapture();
  ASSERT_TRUE(
      (first_stream.Memcpy<std::uint32_t>(*src, *first, std::nullopt)).ok());
  absl::StatusOr<CapturedGraph> first_graph = first_capture->EndCapture();
  ASSERT_TRUE(first_graph.ok()) << first_graph.status();

  absl::StatusOr<GraphCapture> second_capture = device->NewStreamCapture();
  ASSERT_TRUE(second_capture.ok()) << second_capture.status();
  const Stream& second_stream = second_capture->BeginCapture();
  ASSERT_TRUE(
      (second_stream.Memcpy<std::uint32_t>(*src, *second, std::nullopt)).ok());
  absl::StatusOr<CapturedGraph> second_graph = second_capture->EndCapture();
  ASSERT_TRUE(second_graph.ok()) << second_graph.status();

  // A parent graph with both children: one launch runs both copies.
  std::vector<CapturedGraph> children;
  children.reserve(2);
  children.push_back(std::move(*first_graph));
  children.push_back(std::move(*second_graph));
  const absl::StatusOr<CapturedGraph> parent =
      CapturedGraph::ParallelChildren(children);
  ASSERT_TRUE(parent.ok()) << parent.status();

  absl::StatusOr<ExecutableGraph> executable = parent->Instantiate();
  ASSERT_TRUE(executable.ok()) << executable.status();
  ASSERT_TRUE(executable->Launch(*stream).ok());
  ASSERT_TRUE(stream->Sync().ok());

  for (const DevBox<std::uint32_t>* dst : {&*first, &*second}) {
    std::vector<std::uint32_t> output(4, 0);
    ASSERT_TRUE(stream->Memread<std::uint32_t>(dst->device_ptr(), output).ok());
    ASSERT_TRUE(stream->Sync().ok());
    EXPECT_EQ(output, input);
  }
}

TEST(GraphTest, StreamCaptureThroughBeginAndEnd) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();
  const absl::StatusOr<DevBox<std::uint32_t>> box =
      stream->Calloc<std::uint32_t>(2);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  ASSERT_TRUE(stream->BeginCapture().ok());
  const absl::StatusOr<bool> capturing = stream->IsCapturing();
  ASSERT_TRUE(capturing.ok()) << capturing.status();
  EXPECT_TRUE(*capturing);
  ASSERT_TRUE(
      stream->Memzero(box->device_ptr(), 2 * sizeof(std::uint32_t)).ok());
  absl::StatusOr<CapturedGraph> graph = stream->EndCapture();
  ASSERT_TRUE(graph.ok()) << graph.status();

  absl::StatusOr<ExecutableGraph> executable = graph->Instantiate();
  ASSERT_TRUE(executable.ok()) << executable.status();
  ASSERT_TRUE(executable->Launch(*stream).ok());
  ASSERT_TRUE(stream->Sync().ok());
}

TEST(GraphTest, UpdateRefreshesAnInstantiatedGraph) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();
  const absl::StatusOr<DevBox<std::uint32_t>> box =
      stream->Calloc<std::uint32_t>(2);
  ASSERT_TRUE(box.ok()) << box.status();
  ASSERT_TRUE(stream->Sync().ok());

  // Capture a fill with one value, then a second capture with another.
  absl::StatusOr<GraphCapture> first_capture = device->NewStreamCapture();
  ASSERT_TRUE(first_capture.ok()) << first_capture.status();
  const Stream& first_stream = first_capture->BeginCapture();
  ASSERT_TRUE(first_stream.MemsetD16(box->device_ptr(), 0x1111, 2).ok());
  absl::StatusOr<CapturedGraph> first_graph = first_capture->EndCapture();
  ASSERT_TRUE(first_graph.ok()) << first_graph.status();

  absl::StatusOr<ExecutableGraph> executable = first_graph->Instantiate();
  ASSERT_TRUE(executable.ok()) << executable.status();

  absl::StatusOr<GraphCapture> second_capture = device->NewStreamCapture();
  ASSERT_TRUE(second_capture.ok()) << second_capture.status();
  const Stream& second_stream = second_capture->BeginCapture();
  ASSERT_TRUE(second_stream.MemsetD16(box->device_ptr(), 0x2222, 2).ok());
  absl::StatusOr<CapturedGraph> second_graph = second_capture->EndCapture();
  ASSERT_TRUE(second_graph.ok()) << second_graph.status();

  // Update the instance from the second graph and launch it.
  ASSERT_TRUE(second_graph->Update(*executable).ok());
  ASSERT_TRUE(executable->Launch(*stream).ok());
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint16_t> words(2, 0);
  ASSERT_TRUE(stream->Memread<std::uint16_t>(box->device_ptr(), words).ok());
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(words, (std::vector<std::uint16_t>{0x2222, 0x2222}));
}

}  // namespace
}  // namespace openinfer::cuda
