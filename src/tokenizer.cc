// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <variant>

#include <jsoncons/json.hpp>

#include <metalchat/huggingface/tokenizer.h>

#include "huggingface.h"


namespace metalchat {
namespace huggingface {
namespace detail {


/// Defines how to create an empty tokenizer from the HuggingFace model, and how to decode
/// tokens of the HuggingFace vocabulary.
template <typename Tokenizer> struct tokenizer_adaptor;


template <> struct tokenizer_adaptor<text::byte_pair_encoder<char>> {
    text::gpt2_codec codec;

    text::byte_pair_encoder<char>
    make_tokenizer(const tokenizer& model) const
    {
        if (const auto seq = std::get_if<sequence_tokenizer>(&model.pre_tokenizer)) {
            for (const auto& pretokenizer : seq->pretokenizers) {
                const auto split = std::get_if<split_tokenizer>(&pretokenizer);
                if (split == nullptr) {
                    continue;
                }
                if (split->pattern.Regex.empty()) {
                    break;
                }
                return text::byte_pair_encoder<char>(split->pattern.Regex);
            }
        }

        throw std::runtime_error(
            "tokenizer_loader::load: the JSON encoding does not provide "
            "an input sequence regular expression"
        );
    }

    std::string
    decode(const std::string& token) const
    {
        return codec.decode(token);
    }
};


template <> struct tokenizer_adaptor<text::unicode_tokenizer_adaptor<text::sentence_piece>> {
    text::unicode_tokenizer_adaptor<text::sentence_piece>
    make_tokenizer(const tokenizer&) const
    {
        return text::unicode_tokenizer_adaptor<text::sentence_piece>();
    }

    const std::string&
    decode(const std::string& token) const
    {
        return token;
    }
};


} // namespace detail


template <typename Tokenizer>
tokenizer_loader<Tokenizer>::type
tokenizer_loader<Tokenizer>::load(std::istream& is) const
{
    auto model_file = jsoncons::decode_json<detail::tokenizer>(is);

    detail::tokenizer_adaptor<Tokenizer> adaptor;
    auto tokenizer = adaptor.make_tokenizer(model_file);

    for (const auto& [value, key] : model_file.model.vocab) {
        tokenizer.insert(adaptor.decode(value), key);
    }
    for (const auto& token : model_file.added_tokens) {
        tokenizer.insert(adaptor.decode(token.content), token.id);
    }

    return tokenizer;
}


template <typename Tokenizer>
tokenizer_loader<Tokenizer>::type
tokenizer_loader<Tokenizer>::load(const std::filesystem::path& p) const
{
    std::ifstream file(p, std::ios::binary | std::ios::in);
    if (!file.is_open()) {
        throw std::invalid_argument(
            std::format("tokenizer_loader: failed opening file '{}'", p.string())
        );
    }

    return load(file);
}


template struct tokenizer_loader<text::byte_pair_encoder<char>>;
template struct tokenizer_loader<text::unicode_tokenizer_adaptor<text::sentence_piece>>;


} // namespace huggingface
} // namespace metalchat
