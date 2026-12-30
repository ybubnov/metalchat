// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#pragma once

#include <filesystem>
#include <istream>

#include <metalchat/text.h>


namespace metalchat {
namespace huggingface {


/// Tokenizer loader for models distributed through HuggingFace repository.
///
/// HuggingFace maintains its own JSON-based tokenizer format (`tokenizer.json`). This loader
/// performs adaptation of that format into one of the MetalChat tokenizer implementations.
///
/// Note, it does not implement all features available in HuggingFace's tokenizer format, rather
/// queries only the data necessary to create an instance of the specified tokenizer.
///
/// The following tokenizers are supported:
/// - \ref text::byte_pair_encoder, the vocabulary is decoded from the GPT-2 byte-level encoding,
///   and a regular expression is taken from the first `Split` pre-tokenizer of a sequence.
/// - \ref text::sentence_piece (wrapped into \ref text::unicode_tokenizer_adaptor), the
///   vocabulary is used as is.
///
/// ```cpp
/// using namespace metalchat;
///
/// huggingface::tokenizer_loader<text::bpe> loader;
/// auto tokenizer = loader.load(std::filesystem::path("tokenizer.json"));
/// ```
///
/// \tparam Tokenizer A type of the tokenizer to load.
template <typename Tokenizer> struct tokenizer_loader {
    using type = Tokenizer;

    /// Load the tokenizer from the specified input stream.
    ///
    /// \param is An input stream containing a JSON-encoded tokenizer model (HuggingFace format).
    type
    load(std::istream& is) const;

    /// Load the tokenizer from the specified local file.
    ///
    /// \param p A path to the JSON-encoded tokenizer model (HuggingFace format).
    type
    load(const std::filesystem::path& p) const;
};


extern template struct tokenizer_loader<text::byte_pair_encoder<char>>;
extern template struct tokenizer_loader<text::unicode_tokenizer_adaptor<text::sentence_piece>>;


} // namespace huggingface
} // namespace metalchat
