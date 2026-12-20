// async_simple executors for channel tests: a manual one whose scheduled
// work runs only when the test asks, and a single worker thread.

#ifndef OPENINFER_TESTS_UNIT_BASE_TEST_EXECUTORS_H_
#define OPENINFER_TESTS_UNIT_BASE_TEST_EXECUTORS_H_

#include <cstddef>
#include <deque>
#include <thread>
#include <utility>

#include "absl/base/thread_annotations.h"
#include "absl/synchronization/mutex.h"
#include "async_simple/Executor.h"

namespace openinfer::base::testing_support {

// Queues scheduled work until RunPending(); lets a test observe that a
// wake-up was posted to the executor instead of running inline.
class ManualExecutor : public async_simple::Executor {
 public:
  bool schedule(Func func) override {
    const absl::MutexLock lock(mu_);
    queue_.push_back(std::move(func));
    return true;
  }

  bool currentThreadInExecutor() const override {
    const absl::MutexLock lock(mu_);
    return running_ == std::this_thread::get_id();
  }

  async_simple::ExecutorStat stat() const override { return {}; }

  // Runs queued work, including work it schedules, until the queue is empty.
  // Returns the number of functions run.
  std::size_t RunPending() {
    std::size_t ran = 0;
    while (true) {
      Func func;
      {
        const absl::MutexLock lock(mu_);
        if (queue_.empty()) {
          running_ = std::thread::id();
          return ran;
        }
        func = std::move(queue_.front());
        queue_.pop_front();
        running_ = std::this_thread::get_id();
      }
      func();
      ++ran;
    }
  }

  std::size_t Pending() const {
    const absl::MutexLock lock(mu_);
    return queue_.size();
  }

 private:
  mutable absl::Mutex mu_;
  std::deque<Func> queue_ ABSL_GUARDED_BY(mu_);
  std::thread::id running_ ABSL_GUARDED_BY(mu_);
};

// Runs scheduled work in order on one worker thread until destroyed; the
// destructor finishes the queued work first.
class ThreadExecutor : public async_simple::Executor {
 public:
  ThreadExecutor() : worker_([this] { Run(); }) {}
  ThreadExecutor(const ThreadExecutor&) = delete;
  ThreadExecutor& operator=(const ThreadExecutor&) = delete;
  ThreadExecutor(ThreadExecutor&&) = delete;
  ThreadExecutor& operator=(ThreadExecutor&&) = delete;
  ~ThreadExecutor() override {
    {
      const absl::MutexLock lock(mu_);
      stopping_ = true;
    }
    worker_.join();
  }

  bool schedule(Func func) override {
    const absl::MutexLock lock(mu_);
    queue_.push_back(std::move(func));
    return true;
  }

  bool currentThreadInExecutor() const override {
    return std::this_thread::get_id() == worker_.get_id();
  }

  async_simple::ExecutorStat stat() const override { return {}; }

 private:
  void Run() {
    while (true) {
      Func func;
      {
        const absl::MutexLock lock(
            mu_, absl::Condition(this, &ThreadExecutor::HasWorkOrStop));
        if (queue_.empty()) {
          return;
        }
        func = std::move(queue_.front());
        queue_.pop_front();
      }
      func();
    }
  }

  bool HasWorkOrStop() const ABSL_SHARED_LOCKS_REQUIRED(mu_) {
    return !queue_.empty() || stopping_;
  }

  mutable absl::Mutex mu_;
  std::deque<Func> queue_ ABSL_GUARDED_BY(mu_);
  bool stopping_ ABSL_GUARDED_BY(mu_) = false;
  std::thread worker_;
};

}  // namespace openinfer::base::testing_support

#endif  // OPENINFER_TESTS_UNIT_BASE_TEST_EXECUTORS_H_
