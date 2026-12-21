#include <gtest/gtest.h>

#include <CLI/CLI.hpp>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

// GCC 13 cannot prove that Asio 1.24's epoll completion is running on a
// scheduler thread. Keep its diagnostic visible without failing this probe.
#if defined(__GNUC__) && __GNUC__ == 13 && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic warning "-Wnull-dereference"
#endif
#include <ylt/coro_http/coro_http_client.hpp>
#include <ylt/coro_http/coro_http_server.hpp>
#if defined(__GNUC__) && __GNUC__ == 13 && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "minja/minja.hpp"

namespace {

TEST(Abl, StatusOrRoundTrip) {  // NOLINT
  const absl::StatusOr<int> ok = 7;
  ASSERT_TRUE(ok.ok());
  EXPECT_EQ(ok.value(), 7);

  const absl::StatusOr<int> err = absl::NotFoundError("no such thing");
  ASSERT_FALSE(err.ok());
  // Compare code and message: the string form also carries absl's debug
  // source-location trace.
  EXPECT_EQ(err.status().code(), absl::StatusCode::kNotFound);
  EXPECT_EQ(err.status().message(), "no such thing");
  EXPECT_EQ(absl::StrCat("code=", static_cast<int>(err.status().code())),
            "code=5");
}

TEST(NlohmannJson, RoundTrip) {
  const nlohmann::json parsed = nlohmann::json::parse(R"({"a": [1, 2, 3]})");
  EXPECT_EQ(parsed["a"].size(), 3);
  EXPECT_EQ(parsed.dump(), R"({"a":[1,2,3]})");
}

TEST(Cli11, ParsesOptions) {
  CLI::App app{"smoke"};
  int verbose = 0;
  app.add_flag("-v,--verbose", verbose, "verbosity");
  // The vector overload does not strip a program name (unlike argc/argv).
  std::vector<std::string> argv = {"-v"};
  ASSERT_NO_THROW(app.parse(argv));
  EXPECT_EQ(verbose, 1);
}

TEST(Minja, RendersTemplate) {
  const auto tpl = minja::Parser::parse(
      "Hello {{ name }}!",
      minja::Options{/*.trim_blocks=*/false, /*.lstrip_blocks=*/false,
                     /*.keep_trailing_newline=*/false});
  // minja's `json` alias is ordered_json at global scope; be explicit here.
  const auto context =
      minja::Context::make(nlohmann::ordered_json{{"name", "openinfer"}});
  EXPECT_EQ(tpl->render(context), "Hello openinfer!");
}

TEST(CoroHttp, LocalhostRoundTrip) {
#ifdef OPENINFER_TSAN
  GTEST_SKIP() << "coro_http's coroutine runtime trips TSAN in its own "
                  "internals; revisit with the serving spike";
#endif
  using coro_http::coro_http_client;
  using coro_http::coro_http_request;
  using coro_http::coro_http_response;
  using coro_http::coro_http_server;
  using coro_http::GET;
  using coro_http::status_type;

  coro_http_server server(/*thread_num=*/1, /*port=*/0);
  server.set_http_handler<GET>(
      "/hi", [](coro_http_request&, coro_http_response& res) {
        res.set_status_and_content(status_type::ok, "hello ylt");
      });
  // The upstream examples fire-and-forget the start future; the listen loop
  // is up before the first client request completes.
  server.async_start();

  coro_http_client client;
  const auto result =
      client.get("http://127.0.0.1:" + std::to_string(server.port()) + "/hi");
  server.stop();
  ASSERT_EQ(result.status, 200);
  EXPECT_EQ(result.resp_body, "hello ylt");
}

}  // namespace
