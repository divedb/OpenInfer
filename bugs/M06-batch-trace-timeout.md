# M06 调度回放在第一步 Forward 后超时

2026-12-21，已修复。涉及 `tests/differential/batch_trace_test.cc` 和
`src/openinfer/base/token_stream.{h,cc}`。

## 现象与复现

原始回放在 `pp1_single_task` 的第一次 `forward` 后停止推进。日志已到
`FWD-phase4`，随后重复输出 `POLL live=1`。CTest 在 120 秒后终止进程。
单独复现时，用 3 秒外部超时即可观察到相同等待，退出码为 124。

在仓库根目录运行以下命令。修复后同一用例应正常退出。

```sh
cmake --preset host-gcc-debug -B build/host-gcc-debug
cmake --build build/host-gcc-debug --target batch_trace_test scheduler_batcher_test base_token_stream_test
timeout 3s build/host-gcc-debug/tests/differential/batch_trace_test --gtest_filter='*pp1_single_task'
ctest --test-dir build/host-gcc-debug -R '^(batch_trace_test|scheduler_batcher_test|base_token_stream_test)$' --output-on-failure
```

## 等待链

1. 测试主线程调用一次 `Batcher::Forward`，首轮只提交了预填充。该请求要在后续轮次才能生成完三个 token。
2. 主线程在开始下一轮前调用 `poller.join()`。旧轮询线程只有在所有请求都结束且入口仍打开时才退出。请求又需要主线程执行下一轮才能结束，形成循环等待。显式关闭入口时，旧退出条件也永远无法满足。
3. 最后一轮还有另一条等待链。PP1 可以先回收上次采样，发送最后一个 token 并关闭生产端，随后空闲调度器在 `CommandQueue::Recv()` 等待新请求。此时队列里还有待读 token，`IsFinished()` 仍为假。回放要等 `Forward` 返回才会读 token，轮询线程却在等队列被读空才关闭入口。

## 修复

- 保留生产调度器空闲时阻塞接收的语义。回放用 `absl::Notification` 表达本轮结束。`Forward` 返回后先通知观察线程，再等待它退出。入口已关闭时观察线程也直接退出。
- 新增 `TokenStream::Receiver::IsClosed()`，在互斥锁保护下检查通道是否已关闭，允许队列里仍有 token。`IsFinished()` 继续表示已关闭且已读空。观察线程只在所有响应通道都关闭或客户端已断开时关闭入口，唤醒空闲调度器。主线程仍在本轮结束后读取 token，保留最后一个 token 所属的步骤。
- 参考 `reference/harness/src/batch_traces.rs` 的保护机制。如果等待两秒后仍有活动发送端，回放会关闭入口并报告失败步骤。保护路径不能产生通过结果，CTest 的 120 秒上限保持不变。
- 回放恢复后，按 Rust 的 f32 精度解读 JSON 小数，并继续逐项比较十六进制位模式。空 prompt 没有首个 token，跳过对 `prompt_first: null` 的数值转换。未更改 golden 数据。

另外检查了 PD 调度器使用的共享唤醒计数。异步发送立即入队时也需要通知等待者，等待方要在检查两个队列和关闭状态前读取计数，避免错过并发关闭。该问题与上面的回放等待链独立。

## 验证

- `pp1_single_task` 覆盖分步生成与最后一个 token。`admission_closed_before_any_task`、`admission_closed_mid_generation` 及 `pp1_disconnect_before_prefill` 覆盖关闭和断开路径。
- `TokenStreamTest.ProducerCloseEndsAfterDrain` 验证关闭后仍能读到最后一个 token。`CommandQueueTest.AsyncSendAndCloseWakeAnIdleBatcher` 验证异步发送和关闭都会推进共享计数。
- 本地 GCC Debug 全量 48 个 CTest 目标通过，41 条轨迹共耗时 0.55 秒。GCC Release 随机排序重复回放 30 轮、调度单测 20 轮全部通过。Clang Debug、ASan、UBSan、TSan 的相关测试均通过。
