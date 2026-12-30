// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2025 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <metalchat/huggingface/gemma.h>
#include <metalchat/huggingface/lfm.h>
#include <metalchat/huggingface/llama.h>
#include <metalchat/huggingface/tokenizer.h>

#include "metalchat/testing.h"

using namespace metalchat;
using namespace Catch::Matchers;


TEST_CASE("Test llama3 huggingface model adaptor", "[huggingface][integration]")
{
    using layer_type = nn::llama3<bf16>;
    using serializer_type = huggingface::llama3_safetensor_serializer<layer_type>;

    hardware_accelerator gpu0;
    auto repo_path = test_fixture_path() / "meta-llama/Llama-3.2-1B-Instruct";
    auto document_path = repo_path / "model.safetensors";
    auto document = safetensor_document::open(document_path, gpu0);

    auto options = nn::default_llama3_1b_options();
    serializer_type serializer;

    document = serializer.adapt(document);
    for (auto it = document.begin(); it != document.end(); ++it) {
        auto st = *it;
        REQUIRE(!st.name().starts_with("model"));
    }

    REQUIRE(std::distance(document.begin(), document.end()) == 147);
}


TEST_CASE("Test llama3 options serializer", "[huggingface]")
{
    // Some parameter are removed from the HuggingFace's configuration for compactness.
    const std::string options_json = R"({
      "attention_bias": false,
      "attention_dropout": 0.0,
      "head_dim": 64,
      "hidden_act": "silu",
      "hidden_size": 2048,
      "initializer_range": 0.02,
      "intermediate_size": 8192,
      "max_position_embeddings": 131072,
      "mlp_bias": false,
      "model_type": "llama",
      "num_attention_heads": 32,
      "num_hidden_layers": 16,
      "num_key_value_heads": 8,
      "pretraining_tp": 1,
      "rms_norm_eps": 1e-05,
      "rope_scaling": {
        "factor": 32.0,
        "high_freq_factor": 4.0,
        "low_freq_factor": 1.0,
        "original_max_position_embeddings": 8192,
        "rope_type": "llama3"
      },
      "rope_theta": 500000.0,
      "use_cache": true,
      "vocab_size": 128256
    })";

    std::stringstream input(options_json);

    huggingface::llama3_options_serializer serializer;
    auto options = serializer.load(input);

    REQUIRE(options.head_dim == 64);
    REQUIRE(options.n_layers == 16);
    REQUIRE(options.n_heads == 32);
    REQUIRE(options.n_kv_heads == 8);
    REQUIRE(options.max_seq_len == 1024);

    REQUIRE_THAT(options.rope_theta, WithinRel(500000.0, 0.01));
    REQUIRE_THAT(options.norm_eps, WithinRel(1e-5, 0.01));
}


TEST_CASE("Test llama3 tokenizer loader", "[huggingface]")
{
    const std::string tokenizer_json = R"({
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"content": "<|begin_of_text|>",
         "id": 128000,
         "single_word": false,
         "lstrip": false,
         "rstrip": false,
         "normalized": false,
         "special": true},
        {"content": "<|end_of_text|>",
         "id": 128001,
         "single_word": false,
         "lstrip": false,
         "rstrip": false,
         "normalized": false,
         "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": {
        "type": "Sequence",
        "pretokenizers": [
          {
            "type": "Split",
            "pattern": {
              "Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
            },
            "behavior": "Isolated",
            "invert": false
          },
          {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
        ]
      },
      "model": {
        "type": "BPE",
        "dropout": null,
        "unk_token": null,
        "continuing_subword_prefix": null,
        "end_of_word_suffix": null,
        "fuse_unk": false,
        "byte_fallback": false,
        "ignore_merges": true,
        "vocab": {"!": 0, "\"": 1, "#": 2, "$": 3, "%": 4},
        "merges": []
      }
    })";

    std::stringstream input(tokenizer_json);

    huggingface::llama3_tokenizer_loader loader;
    auto tokenizer = loader.load(input);

    using Tokenizer = decltype(tokenizer);
    using TokenizerTraits = text::tokenizer_traits<Tokenizer>;

    REQUIRE(tokenizer.size() == 7);
    REQUIRE(TokenizerTraits::decode(tokenizer, 4) == "%");
    REQUIRE(TokenizerTraits::encode(tokenizer, "#")[0] == 2);
    REQUIRE(TokenizerTraits::encode(tokenizer, "<|begin_of_text|>")[0] == 128000);
}


TEST_CASE("Test gemma3 tokenizer loader", "[huggingface]")
{
    const std::string tokenizer_json = R"({
      "version": "1.0",
      "added_tokens": [
        {"content": "<bos>",
         "id": 2,
         "single_word": false,
         "lstrip": false,
         "rstrip": false,
         "normalized": false,
         "special": true}
      ],
      "pre_tokenizer": {
        "type": "Split",
        "pattern": {"String": " "},
        "behavior": "MergedWithPrevious",
        "invert": false
      },
      "model": {
        "type": "BPE",
        "fuse_unk": true,
        "byte_fallback": true,
        "ignore_merges": false,
        "vocab": {"a": 10, "▁dog": 11, "é": 12},
        "merges": []
      }
    })";

    std::stringstream input(tokenizer_json);

    huggingface::gemma3_tokenizer_loader loader;
    auto tokenizer = loader.load(input);

    using Tokenizer = decltype(tokenizer);
    using TokenizerTraits = text::tokenizer_traits<Tokenizer>;

    REQUIRE(tokenizer.size() == 4);
    REQUIRE(TokenizerTraits::decode(tokenizer, 11) == " dog");
    REQUIRE(TokenizerTraits::encode(tokenizer, " dog")[0] == 11);
    REQUIRE(TokenizerTraits::decode(tokenizer, 12) == "é");
    REQUIRE(TokenizerTraits::encode(tokenizer, "<bos>")[0] == 2);
}


TEST_CASE("Test byte-level vocabulary of tokenizer loader", "[huggingface]")
{
    const std::string tokenizer_json = R"({
      "version": "1.0",
      "added_tokens": [],
      "pre_tokenizer": {
        "type": "Sequence",
        "pretokenizers": [
          {"type": "Split", "pattern": {"Regex": "\\s+|\\S+"}, "behavior": "Isolated", "invert": false}
        ]
      },
      "model": {
        "type": "BPE",
        "fuse_unk": false,
        "byte_fallback": false,
        "ignore_merges": false,
        "vocab": {"Ġdog": 0, "Ċ": 1},
        "merges": []
      }
    })";

    std::stringstream input(tokenizer_json);

    huggingface::tokenizer_loader<text::bpe> loader;
    auto tokenizer = loader.load(input);

    using TokenizerTraits = text::tokenizer_traits<text::bpe>;

    REQUIRE(tokenizer.size() == 2);
    REQUIRE(TokenizerTraits::decode(tokenizer, 0) == " dog");
    REQUIRE(TokenizerTraits::decode(tokenizer, 1) == "\n");
}


TEST_CASE("Test tokenizer loader without regular expression", "[huggingface]")
{
    const std::string tokenizer_json = R"({
      "version": "1.0",
      "added_tokens": [],
      "pre_tokenizer": {
        "type": "Split",
        "pattern": {"String": " "},
        "behavior": "MergedWithPrevious",
        "invert": false
      },
      "model": {
        "type": "BPE",
        "fuse_unk": false,
        "byte_fallback": false,
        "ignore_merges": false,
        "vocab": {"a": 0},
        "merges": []
      }
    })";

    std::stringstream input(tokenizer_json);

    huggingface::tokenizer_loader<text::bpe> loader;
    REQUIRE_THROWS_MATCHES(
        loader.load(input), std::runtime_error,
        MessageMatches(ContainsSubstring("does not provide an input sequence regular expression"))
    );
}


TEMPLATE_TEST_CASE(
    "Test tokenizer loader with missing file",
    "[huggingface]",
    huggingface::llama3_tokenizer_loader,
    huggingface::gemma3_tokenizer_loader,
    huggingface::lfm2_tokenizer_loader
)
{
    TestType loader;
    const std::filesystem::path path("does-not-exist/tokenizer.json");
    REQUIRE_THROWS_AS(loader.load(path), std::invalid_argument);
}
