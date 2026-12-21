#include "openinfer/disagg/protocol.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/str_format.h"
#include "openinfer/config/model_config.h"
#include "openinfer/disagg/layout.h"
#include "openinfer/disagg/sha256.h"
#include "openinfer/engine/kv_cache_arena.h"
#include "support/required.h"

namespace openinfer::disagg {
namespace {

constexpr std::uint64_t kLayerBytes = 64ULL * 576;
constexpr std::uint64_t kFullPageBytes = 61 * kLayerBytes;
constexpr std::uint64_t kStagePageBytes = 31 * kLayerBytes;

std::string Hex(const std::array<std::uint8_t, 32>& digest) {
  std::string out;
  out.reserve(64);
  for (const std::uint8_t byte : digest) {
    absl::StrAppendFormat(&out, "%02x", byte);
  }
  return out;
}

std::vector<engine::KvCacheArena> Arenas(std::uint64_t page_bytes) {
  std::vector<engine::KvCacheArena> arenas;
  for (std::size_t rank = 0; rank < 8; ++rank) {
    arenas.push_back(engine::KvCacheArena{
        .rank = rank,
        .address =
            0x1000 + static_cast<std::uint64_t>(rank) * 0x10'0000'0000ULL,
        .length = 4 * static_cast<std::size_t>(page_bytes),
        .page_bytes = static_cast<std::size_t>(page_bytes)});
  }
  return arenas;
}

KimiCacheLayout KimiLayout() { return KimiCacheLayout{61, 576}; }

CacheLayout Layout() {
  auto layout = KimiFp8Layout(KimiLayout(), Arenas(kFullPageBytes), 1);
  CHECK(layout.ok()) << layout.status();
  return *layout;
}

AttachDestinationRequest Destination(std::span<const std::uint32_t> tokens) {
  const CacheLayout layout = Layout();
  const std::size_t prefill_tokens = tokens.size();
  const std::size_t pages_required =
      (prefill_tokens + layout.tokens_per_page - 1) / layout.tokens_per_page;
  AttachDestinationRequest request;
  request.destination.prompt_token_count = tokens.size();
  request.destination.prefill_token_count = tokens.size();
  request.destination.prompt_token_digest = PromptTokenDigest(tokens);
  request.destination.layout = layout;
  request.destination.mooncake.endpoint = "10.0.0.2:15123";
  for (std::uint32_t rank = 0; rank < layout.tensor_parallel_size; ++rank) {
    DestinationRank parsed_rank;
    parsed_rank.rank = rank;
    for (std::size_t logical_page = 0; logical_page < pages_required;
         ++logical_page) {
      DestinationPage page;
      page.logical_page = static_cast<std::uint32_t>(logical_page);
      page.physical_page = 42 + static_cast<std::uint32_t>(logical_page);
      page.address = absl::StrFormat(
          "0x%x",
          0x1000 + static_cast<std::uint64_t>(rank) * 0x10'0000'0000ULL +
              static_cast<std::uint64_t>(logical_page) * layout.page_bytes);
      page.valid_tokens = static_cast<std::uint32_t>(std::min<std::size_t>(
          prefill_tokens - logical_page * layout.tokens_per_page,
          layout.tokens_per_page));
      parsed_rank.pages.push_back(page);
    }
    request.destination.mooncake.ranks.push_back(std::move(parsed_rank));
  }
  return request;
}

TEST(Sha256Test, MatchesFipsVectors) {
  EXPECT_EQ(Hex(Sha256({})),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  const std::string abc = "abc";
  EXPECT_EQ(Hex(Sha256(std::vector<std::uint8_t>(abc.begin(), abc.end()))),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  const std::string long_input =
      "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  EXPECT_EQ(Hex(Sha256(std::vector<std::uint8_t>(long_input.begin(),
                                                 long_input.end()))),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

TEST(PromptDigestTest, UsesOrderedLittleEndianU32Values) {
  const std::vector<std::uint32_t> tokens{1, 2};
  const std::string digest = PromptTokenDigest(tokens);

  EXPECT_TRUE(digest.starts_with("sha256:"));
  EXPECT_EQ(digest.size(), 71U);
  EXPECT_NE(digest, PromptTokenDigest(std::vector<std::uint32_t>{2, 1}));
  EXPECT_NE(digest, PromptTokenDigest(std::vector<std::uint32_t>{1, 2, 0}));
}

TEST(AddressParserTest, RejectsNoncanonicalValues) {
  auto ok = ParseAddress("0xabcdef");
  ASSERT_TRUE(ok.ok());
  EXPECT_EQ(*ok, 0xabcdefU);
  EXPECT_FALSE(ParseAddress("abcdef").ok());
  EXPECT_FALSE(ParseAddress("0xABCDEF").ok());
  EXPECT_FALSE(ParseAddress("0x").ok());
}

TEST(DestinationValidationTest, ChecksManifestIdentityAndRanges) {
  const std::vector<std::uint32_t> tokens(64, 7);
  const AttachDestinationRequest request = Destination(tokens);
  EXPECT_TRUE(ValidateAttachDestination(request, tokens, Layout()).ok());

  CacheLayout invalid_source = Layout();
  invalid_source.pipeline_parallel_size = 0;
  EXPECT_FALSE(ValidateAttachDestination(request, tokens, invalid_source).ok());

  AttachDestinationRequest bad_digest = Destination(tokens);
  bad_digest.destination.prompt_token_digest += "0";
  EXPECT_EQ(ValidateAttachDestination(bad_digest, tokens, Layout()).message(),
            "destination prompt token digest does not match prefill request");

  const std::vector<std::uint32_t> overlap_tokens(129, 7);
  AttachDestinationRequest overlap = Destination(overlap_tokens);
  overlap.destination.mooncake.ranks[0].pages[1].address = "0x1001";
  EXPECT_EQ(
      ValidateAttachDestination(overlap, overlap_tokens, Layout()).message(),
      "destination rank 0 page ranges overlap");
}

TEST(DestinationValidationTest, AllowsReorderingAndTouchingRanges) {
  const std::vector<std::uint32_t> tokens(4 * 64 + 1, 7);
  AttachDestinationRequest request = Destination(tokens);
  auto& pages = request.destination.mooncake.ranks[0].pages;
  pages[0].address = absl::StrFormat("0x%x", 0x1000 + 3 * kFullPageBytes);
  pages[3].address = "0x1000";
  EXPECT_TRUE(ValidateAttachDestination(request, tokens, Layout()).ok());

  pages[4].address = absl::StrFormat("0x%x", 0x1000 + 3 * kFullPageBytes + 1);
  EXPECT_EQ(ValidateAttachDestination(request, tokens, Layout()).message(),
            "destination rank 0 page ranges overlap");
}

TEST(DestinationValidationTest, Tp4Pp2SourceAcceptsOnlyTp8Pp1Destination) {
  auto source = KimiFp8Layout(KimiLayout(), Arenas(kStagePageBytes), 2);
  ASSERT_TRUE(source.ok()) << source.status();
  EXPECT_EQ(source->tensor_parallel_size, 4U);
  EXPECT_EQ(source->pipeline_parallel_size, 2U);
  EXPECT_EQ(source->page_bytes, kStagePageBytes);

  const std::vector<std::uint32_t> tokens(65, 7);
  const AttachDestinationRequest destination = Destination(tokens);
  EXPECT_TRUE(ValidateAttachDestination(destination, tokens, *source).ok());

  // Every single-field mutation of the destination layout is rejected.
  using Mutation = void (*)(CacheLayout&);
  const std::array<Mutation, 9> mutations = {
      [](CacheLayout& l) { l.protocol_version = 2; },
      [](CacheLayout& l) { l.layout_version = 2; },
      [](CacheLayout& l) { l.architecture = "other"; },
      [](CacheLayout& l) { l.tokens_per_page = 32; },
      [](CacheLayout& l) { l.row_width = 288; },
      [](CacheLayout& l) { l.row_bytes = 288; },
      [](CacheLayout& l) { l.layer_count = 60; },
      [](CacheLayout& l) { l.page_bytes = kStagePageBytes; },
      [](CacheLayout& l) {
        l.tensor_parallel_size = 4;
        l.pipeline_parallel_size = 2;
      }};
  for (const Mutation& mutate : mutations) {
    auto changed = destination.destination.layout;
    mutate(changed);
    auto request = destination;
    request.destination.layout = std::move(changed);
    EXPECT_EQ(ValidateAttachDestination(request, tokens, *source).message(),
              "destination cache layout does not match prefill server");
  }

  AttachDestinationRequest bad_rank = destination;
  bad_rank.destination.mooncake.ranks[4].rank = 0;
  EXPECT_EQ(ValidateAttachDestination(bad_rank, tokens, *source).message(),
            "destination ranks must be unique and ordered");

  AttachDestinationRequest bad_page = destination;
  bad_page.destination.mooncake.ranks[7].pages[1].valid_tokens = 64;
  EXPECT_FALSE(ValidateAttachDestination(bad_page, tokens, *source).ok());
}

void CheckArenaMutations(std::size_t stages, std::uint64_t page_bytes) {
  std::vector<engine::KvCacheArena> valid = Arenas(page_bytes);
  EXPECT_TRUE(KimiFp8Layout(KimiLayout(), valid, stages).ok());

  std::vector<engine::KvCacheArena> wrong_rank = valid;
  wrong_rank[4].rank = 0;
  EXPECT_FALSE(KimiFp8Layout(KimiLayout(), wrong_rank, stages).ok());

  std::vector<engine::KvCacheArena> wrong_stride = valid;
  wrong_stride[4].page_bytes += static_cast<std::size_t>(kLayerBytes);
  EXPECT_FALSE(KimiFp8Layout(KimiLayout(), wrong_stride, stages).ok());

  valid[4].length += static_cast<std::size_t>(page_bytes);
  EXPECT_FALSE(KimiFp8Layout(KimiLayout(), valid, stages).ok());
}

TEST(ArenaLayoutTest, RejectsWrongStridesRanksAndPageCounts) {
  for (const auto& [stages, page_bytes] :
       std::array<std::pair<std::size_t, std::uint64_t>, 2>{
           {{1, kFullPageBytes}, {2, kStagePageBytes}}}) {
    CheckArenaMutations(stages, page_bytes);
  }
  EXPECT_FALSE(KimiFp8Layout(KimiLayout(), Arenas(1234), 1).ok());
}

TEST(KimiLayoutTest, ModelConfigDrivesTheLayout) {
  const std::string json = R"json({
    "model_type": "kimi_k2", "attention_dropout": 0.0,
    "bos_token_id": 1, "eos_token_id": 2,
    "hidden_act": "silu", "hidden_size": 1024,
    "initializer_range": 0.02, "intermediate_size": 2048,
    "max_position_embeddings": 4096, "num_attention_heads": 8,
    "num_hidden_layers": 65, "num_key_value_heads": 1,
    "rms_norm_eps": 0.00001, "rope_theta": 10000.0,
    "torch_dtype": "bfloat16", "use_cache": true, "vocab_size": 128,
    "q_lora_rank": 128, "kv_lora_rank": 576, "qk_rope_head_dim": 64,
    "qk_nope_head_dim": 128, "v_head_dim": 128,
    "n_routed_experts": 8, "n_shared_experts": 1,
    "moe_intermediate_size": 2048, "num_experts_per_tok": 2,
    "first_k_dense_replace": 1, "scoring_func": "sigmoid"
  })json";
  auto parsed = config::ModelConfig::Parse(json);
  ASSERT_TRUE(parsed.ok()) << parsed.status();

  auto kimi = KimiCacheLayout::FromModelConfig(*parsed);
  ASSERT_TRUE(kimi.ok()) << kimi.status();
  const std::uint64_t source_bytes = 33ULL * 64 * 640;
  const std::uint64_t target_bytes = 65ULL * 64 * 640;
  auto source = KimiFp8Layout(*kimi, Arenas(source_bytes), 2);
  auto target = KimiFp8Layout(*kimi, Arenas(target_bytes), 1);
  ASSERT_TRUE(source.ok() && target.ok());
  EXPECT_EQ(source->layer_count, 65U);
  EXPECT_EQ(source->row_width, 640U);
  EXPECT_EQ(source->page_bytes, source_bytes);
  auto decoded = source->DecodedLayout();
  ASSERT_TRUE(decoded.ok()) << decoded.status();
  EXPECT_EQ(*decoded, *target);

  const std::vector<std::uint32_t> tokens{7};
  AttachDestinationRequest request = Destination(tokens);
  request.destination.layout = *target;
  EXPECT_TRUE(ValidateAttachDestination(request, tokens, *source).ok());
  request.destination.layout = Layout();
  EXPECT_FALSE(ValidateAttachDestination(request, tokens, *source).ok());

  config::ModelConfig llama = *parsed;
  llama.model_type = config::ModelType::kLlama;
  EXPECT_FALSE(KimiCacheLayout::FromModelConfig(llama).ok());
}

TEST(ProtocolJsonTest, RoundTripsEveryValue) {
  const std::vector<std::uint32_t> tokens(65, 7);
  const AttachDestinationRequest request = Destination(tokens);

  const auto layout_json = ToJson(request.destination.layout);
  ASSERT_TRUE(layout_json.ok()) << layout_json.status();
  const auto layout = ParseCacheLayout(*layout_json);
  ASSERT_TRUE(layout.ok()) << layout.status();
  EXPECT_EQ(*layout, request.destination.layout);

  const auto destination_json = ToJson(request.destination);
  ASSERT_TRUE(destination_json.ok()) << destination_json.status();
  const auto destination = ParseDestination(*destination_json);
  ASSERT_TRUE(destination.ok()) << destination.status();
  EXPECT_EQ(destination->prompt_token_digest,
            request.destination.prompt_token_digest);
  ASSERT_EQ(destination->mooncake.ranks.size(), 8U);
  EXPECT_EQ(destination->mooncake.ranks[3].pages[1].address,
            request.destination.mooncake.ranks[3].pages[1].address);
  // Re-serializing the parsed value is stable.
  const auto again = ToJson(*destination);
  ASSERT_TRUE(again.ok()) << again.status();
  EXPECT_EQ(*again, *destination_json);

  const auto request_json = ToJson(request);
  ASSERT_TRUE(request_json.ok()) << request_json.status();
  const auto reparsed = ParseAttachDestinationRequest(*request_json);
  ASSERT_TRUE(reparsed.ok()) << reparsed.status();

  TransferReceipt receipt;
  receipt.request_id = "req-1";
  receipt.status = "ok";
  receipt.transferred_tokens = 65;
  receipt.transferred_bytes = 16 * kFullPageBytes;
  receipt.first_token = 42;
  receipt.finished = true;
  const auto receipt_json = ToJson(receipt);
  ASSERT_TRUE(receipt_json.ok()) << receipt_json.status();
  const auto reparsed_receipt = ParseTransferReceipt(*receipt_json);
  ASSERT_TRUE(reparsed_receipt.ok()) << reparsed_receipt.status();
  EXPECT_EQ(reparsed_receipt->transferred_bytes, 16 * kFullPageBytes);
  EXPECT_TRUE(reparsed_receipt->finished);
}

TEST(ProtocolJsonTest, RejectsUnknownMembersAndSpellings) {
  const auto layout = Layout();
  const auto base = ToJson(layout);
  ASSERT_TRUE(base.ok()) << base.status();

  EXPECT_FALSE(ParseCacheLayout(*base + ",\"extra\":1}").ok());
  auto truncated = *base;
  EXPECT_FALSE(
      ParseCacheLayout(truncated.replace(truncated.find(",\"layer_count\""),
                                         std::string::npos, "}"))
          .ok());

  // An unknown cache dtype spelling is rejected at parse time.
  std::string unknown = *base;
  const std::string needle = "\"fp8_e4m3\"";
  unknown.replace(unknown.find(needle), needle.size(), "\"uint8\"");
  EXPECT_FALSE(ParseCacheLayout(unknown).ok());
}

TEST(QwenLayoutTest, DescribesStateRegionsAndRoundTrips) {
  const std::string json = R"json({
    "model_type": "qwen3_5_moe", "attention_dropout": 0.0,
    "eos_token_id": 248044, "full_attention_interval": 4,
    "head_dim": 256, "hidden_act": "silu", "hidden_size": 3072,
    "initializer_range": 0.02, "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128, "linear_num_key_heads": 16,
    "linear_num_value_heads": 64, "linear_value_head_dim": 128,
    "mamba_ssm_dtype": "float32", "max_position_embeddings": 262144,
    "moe_intermediate_size": 1024, "num_attention_heads": 32,
    "num_experts": 256, "num_experts_per_tok": 8,
    "num_hidden_layers": 48, "num_key_value_heads": 2,
    "partial_rotary_factor": 0.5, "rms_norm_eps": 1e-06,
    "rope_theta": 5000000.0, "shared_expert_intermediate_size": 1024,
    "torch_dtype": "bfloat16", "use_cache": true, "vocab_size": 248320
  })json";
  auto parsed = config::ModelConfig::Parse(json);
  ASSERT_TRUE(parsed.ok()) << parsed.status();

  // Two ranks, one stage: the full row is 1024 elements (2 kv heads x
  // 256, key and value) of bf16, halved per rank; a page is 64 tokens
  // over 12 attention layers.
  constexpr std::uint64_t page_bytes = 64ULL * 1024 * 12;
  std::vector<engine::KvCacheArena> arenas;
  for (std::size_t rank = 0; rank < 2; ++rank) {
    arenas.push_back(engine::KvCacheArena{
        .rank = rank,
        .address = 0x4000 + rank * 0x1'0000'0000,
        .length = 16 * static_cast<std::size_t>(page_bytes),
        .page_bytes = static_cast<std::size_t>(page_bytes)});
  }
  auto layout = QwenCacheLayout(*parsed, arenas, 2, 1, "checkpoint-A");
  ASSERT_TRUE(layout.ok()) << layout.status();
  EXPECT_EQ(layout->architecture, "qwen3_5_moe");
  EXPECT_EQ(layout->cache_dtype, CacheDtype::kBfloat16);
  EXPECT_EQ(layout->layer_count, 12U);
  EXPECT_EQ(layout->row_width, 1024U);
  EXPECT_EQ(layout->row_bytes, 1024U);
  EXPECT_EQ(layout->page_bytes, page_bytes);
  const auto& state = ::openinfer::testing::Required(layout->state);
  ASSERT_EQ(state.regions.size(), 2U);
  EXPECT_EQ(state.regions[0].kind, "conv");
  EXPECT_EQ(state.regions[0].layer_count, 36U);
  // Conv channels per rank: (2*8*128 + 32*128) * 3 steps * 2 bytes.
  EXPECT_EQ(state.regions[0].layer_stride, 12288U / 2 * 3 * 2);
  EXPECT_EQ(state.regions[0].dtype, "bf16");
  EXPECT_EQ(state.regions[1].kind, "recurrent");
  EXPECT_EQ(state.regions[1].dtype, "f32");
  // Recurrent per rank: 32 x 128 x 128 f32 elements.
  EXPECT_EQ(state.regions[1].layer_stride, 32U * 128U * 128U * 4U);
  EXPECT_EQ(state.bytes_per_slot,
            36U * (12288U / 2 * 3 * 2 + 32U * 128U * 128U * 4U));

  // The state block survives the JSON round trip; a dense Qwen layout
  // omits it entirely.
  const auto encoded = ToJson(*layout);
  ASSERT_TRUE(encoded.ok()) << encoded.status();
  const auto decoded = ParseCacheLayout(*encoded);
  ASSERT_TRUE(decoded.ok()) << decoded.status();
  EXPECT_EQ(*decoded, *layout);

  const std::vector<std::uint32_t> tokens(65, 7);
  auto request = Destination(tokens);
  auto& dest = request.destination;
  dest.layout = *layout;
  dest.mooncake.ranks.resize(2);
  EXPECT_FALSE(ValidateAttachDestination(request, tokens, *layout).ok());
  for (auto& rank : dest.mooncake.ranks) {
    rank.state_address = "0x8000000";
    rank.state_bytes = state.bytes_per_slot;
  }
  ASSERT_TRUE(ValidateAttachDestination(request, tokens, *layout).ok());
  auto encoded_request = ToJson(request);
  ASSERT_TRUE(encoded_request.ok());
  auto round_trip = ParseAttachDestinationRequest(*encoded_request);
  ASSERT_TRUE(round_trip.ok()) << round_trip.status();
  EXPECT_EQ(*round_trip, request);
  ::openinfer::testing::Required(dest.layout.state).regions[1].layer_stride *=
      2;
  EXPECT_FALSE(ValidateAttachDestination(request, tokens, *layout).ok());
  dest.layout = *layout;
  ::openinfer::testing::Required(dest.layout.qwen).checkpoint = "checkpoint-B";
  EXPECT_FALSE(ValidateAttachDestination(request, tokens, *layout).ok());
  dest.layout = *layout;
  auto& rank = dest.mooncake.ranks.front();
  --rank.state_bytes;
  EXPECT_FALSE(ValidateAttachDestination(request, tokens, *layout).ok());
  ++rank.state_bytes;
  for (const auto* bad :
       {"0x0", "0xFFFFFFFF", "0xffffffffffffffff", "0x1000"}) {
    rank.state_address = bad;
    EXPECT_FALSE(ValidateAttachDestination(request, tokens, *layout).ok());
  }
}

TEST(ProtocolJsonTest, WrongTypesAndIntegerOverflowReturnErrors) {
  const auto encoded = ToJson(Layout());
  ASSERT_TRUE(encoded.ok());
  for (const std::string value :
       {"-1", "4294967297", "true", "null", "[]", "1.5"}) {
    auto bad = *encoded;
    const auto pos = bad.find("\"protocol_version\":1");
    ASSERT_NE(pos, std::string::npos);
    bad.replace(pos + 19, 1, value);
    EXPECT_FALSE(ParseCacheLayout(bad).ok()) << bad;
  }
}

}  // namespace
}  // namespace openinfer::disagg
