#ifndef OPENINFER_SERVING_CORO_HTTP_H_
#define OPENINFER_SERVING_CORO_HTTP_H_

// As in third_party_smoke_test, GCC 13 cannot infer that epoll completion
// always runs on an Asio scheduler thread. Keep the diagnostic visible for
// the pinned dependency and restore -Werror before compiling project code.
#if defined(__GNUC__) && __GNUC__ == 13 && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic warning "-Wnull-dereference"
#endif
#include "ylt/coro_http/coro_http_server.hpp"
#if defined(__GNUC__) && __GNUC__ == 13 && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#endif  // OPENINFER_SERVING_CORO_HTTP_H_
