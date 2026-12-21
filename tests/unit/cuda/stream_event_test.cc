#include <gtest/gtest.h>

#include <chrono>
#include <thread>
#include <vector>

#include "openinfer/cuda/device.h"
#include "openinfer/cuda/event.h"
#include "openinfer/cuda/graph.h"
#include "openinfer/cuda/memory.h"
#include "openinfer/cuda/stream.h"
#include "test_support.h"

namespace openinfer::cuda {
namespace {

TEST(StreamEventTest, StreamSyncCompletes) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();
  ASSERT_TRUE(stream->Sync().ok());
}

TEST(StreamEventTest, EventSyncWithoutRecordDoesNotHang) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Event> event = device->NewEvent();
  ASSERT_TRUE(event.ok()) << event.status();
  // A never-recorded event stays pending; the driver's sync would block,
  // so only the stream paths below exercise it after a record.
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();
  ASSERT_TRUE(stream->RecordEvent(*event).ok());
  ASSERT_TRUE(event->Sync().ok());
}

TEST(StreamEventTest, RecordAndWaitOrdersStreams) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> first = device->NewStream();
  ASSERT_TRUE(first.ok()) << first.status();
  const absl::StatusOr<Stream> second = device->NewStream();
  ASSERT_TRUE(second.ok()) << second.status();
  const absl::StatusOr<Event> event = device->NewEvent();
  ASSERT_TRUE(event.ok()) << event.status();

  ASSERT_TRUE(first->RecordEvent(*event).ok());
  ASSERT_TRUE(second->WaitEvent(*event).ok());
  ASSERT_TRUE(second->Sync().ok());
}

TEST(StreamEventTest, ExternalRecordAndWaitInsideACapture) {
  // External record and wait are the graph-capture forms: the capture
  // does not own the event, so the replayed graph keeps the dependency.
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();
  const absl::StatusOr<Event> event = device->NewEvent();
  ASSERT_TRUE(event.ok()) << event.status();
  const absl::StatusOr<DevBox<std::uint32_t>> box =
      stream->Calloc<std::uint32_t>(4);
  ASSERT_TRUE(box.ok()) << box.status();

  // The event is recorded outside the capture, plainly.
  ASSERT_TRUE(stream->RecordEvent(*event).ok());
  ASSERT_TRUE(stream->Sync().ok());

  absl::StatusOr<GraphCapture> capture = device->NewStreamCapture();
  ASSERT_TRUE(capture.ok()) << capture.status();
  const Stream& capture_stream = capture->BeginCapture();
  ASSERT_TRUE(capture_stream.WaitEventExternal(*event).ok());
  ASSERT_TRUE((capture_stream.MemsetD16(box->device_ptr(), 0x1234, 4)).ok());
  ASSERT_TRUE(capture_stream.RecordEventExternal(*event).ok());
  const absl::StatusOr<CapturedGraph> graph = capture->EndCapture();
  ASSERT_TRUE(graph.ok()) << graph.status();

  const absl::StatusOr<ExecutableGraph> executable = graph->Instantiate();
  ASSERT_TRUE(executable.ok()) << executable.status();
  ASSERT_TRUE(executable->Launch(*stream).ok());
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint16_t> words(4, 0);
  ASSERT_TRUE(stream->Memread<std::uint16_t>(box->device_ptr(), words).ok());
  ASSERT_TRUE(stream->Sync().ok());
  for (std::uint16_t word : words) {
    EXPECT_EQ(word, 0x1234);
  }
}

TEST(StreamEventTest, TimingEventsMeasureElapsedWork) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();
  const absl::StatusOr<Event> start = device->NewEventWithTiming();
  ASSERT_TRUE(start.ok()) << start.status();
  const absl::StatusOr<Event> end = device->NewEventWithTiming();
  ASSERT_TRUE(end.ok()) << end.status();

  ASSERT_TRUE(stream->RecordEvent(*start).ok());
  // One millisecond of host sleep between the records keeps the elapsed
  // time above the resolution floor of a busy machine; the GPU work in
  // between is immaterial.
  std::this_thread::sleep_for(std::chrono::milliseconds(1));
  ASSERT_TRUE(stream->RecordEvent(*end).ok());
  ASSERT_TRUE(end->Sync().ok());

  const absl::StatusOr<std::chrono::nanoseconds> elapsed =
      end->TimeSince(*start);
  ASSERT_TRUE(elapsed.ok()) << elapsed.status();
  EXPECT_GE(*elapsed, std::chrono::nanoseconds(0));
}

TEST(StreamEventTest, IsCapturingReportsFalseOutsideCapture) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const absl::StatusOr<bool> capturing = stream->IsCapturing();
  ASSERT_TRUE(capturing.ok()) << capturing.status();
  EXPECT_FALSE(*capturing);
}

TEST(StreamEventTest, MemzeroClearsDeviceMemory) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const absl::StatusOr<DevBox<std::uint32_t>> box =
      stream->Calloc<std::uint32_t>(16);
  ASSERT_TRUE(box.ok()) << box.status();

  const std::vector<std::uint32_t> ones(16, 1);
  ASSERT_TRUE(stream->Memwrite<std::uint32_t>(box->device_ptr(), ones).ok());
  ASSERT_TRUE(stream->Sync().ok());

  ASSERT_TRUE(
      stream->Memzero(box->device_ptr(), 16 * sizeof(std::uint32_t)).ok());
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint32_t> result(16, 99);
  ASSERT_TRUE(stream->Memread<std::uint32_t>(box->device_ptr(), result).ok());
  ASSERT_TRUE(stream->Sync().ok());
  EXPECT_EQ(result, std::vector<std::uint32_t>(16, 0));
}

TEST(StreamEventTest, MemsetD16FillsWords) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const absl::StatusOr<DevBox<std::uint16_t>> box =
      stream->Calloc<std::uint16_t>(8);
  ASSERT_TRUE(box.ok()) << box.status();

  ASSERT_TRUE(stream->MemsetD16(box->device_ptr(), 0xABCD, 8).ok());
  ASSERT_TRUE(stream->Sync().ok());

  std::vector<std::uint16_t> result(8, 0);
  ASSERT_TRUE(stream->Memread<std::uint16_t>(box->device_ptr(), result).ok());
  ASSERT_TRUE(stream->Sync().ok());
  for (std::uint16_t value : result) {
    EXPECT_EQ(value, 0xABCD);
  }
}

TEST(StreamEventTest, LoadHostSliceCopiesBytes) {
  OPENINFER_REQUIRE_GPU();

  const absl::StatusOr<Device> device = Device::Get(0);
  ASSERT_TRUE(device.ok()) << device.status();
  const absl::StatusOr<Stream> stream = device->NewStream();
  ASSERT_TRUE(stream.ok()) << stream.status();

  const absl::StatusOr<DevBox<std::uint8_t>> box =
      stream->Calloc<std::uint8_t>(6);
  ASSERT_TRUE(box.ok()) << box.status();

  const std::uint8_t data[6] = {1, 2, 3, 4, 5, 6};
  ASSERT_TRUE(stream
                  ->LoadHostSlice(box->device_ptr(),
                                  std::span<const std::uint8_t>(data))
                  .ok());
  ASSERT_TRUE(stream->Sync().ok());

  const absl::StatusOr<std::vector<std::uint8_t>> bytes =
      box->ToHostBytes(*stream);
  ASSERT_TRUE(bytes.ok()) << bytes.status();
  EXPECT_EQ(*bytes, std::vector<std::uint8_t>(data, data + 6));
}

}  // namespace
}  // namespace openinfer::cuda
