# OpenInfer 待办事项

## M07 · 优先排查 HTTP 并发吞吐

- [ ] 分别测量请求入队到调度器唤醒、首个 token 返回、JSON 序列化和 SSE 写入的耗时，定位并发瓶颈。
- [ ] 优化后复跑正确性和负载测试，记录同机对比结果。按[路线图 §10.11](roadmap.md#1011-serving--http-server-and-application-bootstrap)核对请求吞吐和 SSE 每 token 开销。

2026-12-23 在 `main` 的 `2632cac` 上复测，8 客户端并发时多轮均低于 Rust 参考服务。根因待定位。下表为每轮每客户端 500 个请求、每请求生成 5 个 token、共 5 轮的中位数。

| 格式 | OpenInfer（请求/秒） | Rust（请求/秒） | 相对 Rust |
| --- | ---: | ---: | ---: |
| JSON | 16,744 | 21,816 | −23.2% |
| SSE | 16,503 | 19,854 | −16.9% |

### 本地复现

按[开发指南](docs/DEVELOPING.md#host-http-server)准备两个 Release 服务端。使用 FakeExecutor 和本机回环网络，无需 H20。停止其他构建和压测后，在仓库根目录执行以下命令。

```sh
server=build/host-gcc-release/apps/openinfer_server
reference=build/http-reference/release/http-reference
python3 -B tests/differential/http_diff_test.py --server "$server" --reference "$reference" &&
  python3 -B tests/differential/http_load.py --server "$server" --reference "$reference"
```

验收时，240 个 HTTP 响应和 64 个并发请求应继续与 Rust 一致，8 客户端下 JSON 和 SSE 的吞吐中位数应达到同轮 Rust 水平。负载脚本只报告速率，退出码为零不代表性能达标。可加 `--token-slope` 估算单客户端每增加一个 token 的端到端耗时。上次结果受噪声影响，仍需单独测量 SSE 写入开销。

## M08 · 跟踪 WSL 下 CUDA 驱动的间歇性 TSan 报告

- [ ] 在更新驱动后复测，记录驱动版本、触发次数以及文件描述符的读写调用栈。

反复申请和释放 CUDA 主上下文时，TSan 报告 `libcuda.so` 内部对同一文件描述符的 `read` 与 `close` 存在竞态。仅调用 CUDA 驱动的本地探针在 5 次运行中触发 1 次。当前[内存回归测试](tests/unit/cuda/memory_test.cc)复用主上下文，连续 10 次通过。该测试检查异步释放安全性，无法稳定复现驱动报告。

```sh
build/host-tsan/tests/unit/cuda/cuda_memory_test \
  --gtest_filter=MemoryTest.DroppingABoxRightAfterAsyncWorkIsSafe \
  --gtest_repeat=10
```
