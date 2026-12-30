// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Yakau Bubnou
// SPDX-FileType: SOURCE

#pragma once

#include <algorithm>

#include <metalchat/text/bpe.h>
#include <metalchat/text/unicode_tokenizer.h>


namespace metalchat {
namespace text {


/// A tokenizer that applies byte-pair tokenizer directly on unicode text.
class sentence_piece {
public:
    using char_type = char32_t;
    using Tokenizer = byte_pair_encoder<char_type>;

    using string_type = Tokenizer::string_type;
    using index_type = Tokenizer::index_type;

    /// The \ref sentence_piece copy constructor.
    sentence_piece(const sentence_piece&) = default;

    /// The \ref sentence_piece default constructor.
    sentence_piece()
    : _M_bpe(UR"(.*)")
    {}

    template <input_token_iterator_t<char_type> InputIt>
    sentence_piece(InputIt first, InputIt last)
    : _M_bpe(first, last, UR"(.*)")
    {}

    /// \copydoc byte_pair_encoder::insert
    void
    insert(const string_type& value, index_type id)
    {
        _M_bpe.insert(value, id);
    }

    /// \copydoc byte_pair_encoder::insert_back
    void
    insert_back(const string_type& value)
    {
        _M_bpe.insert_back(value);
    }

    /// \copydoc byte_pair_encoder::size
    std::size_t
    size() const
    {
        return _M_bpe.size();
    }

    /// Encode the provided string into tokens.
    ///
    /// The method replaces all white space characters with a special unicode symbols, and
    /// then encodes the whole sequence using byte-pair encoding.
    template <std::output_iterator<index_type> OutputIt>
    OutputIt
    encode(const string_type& s, OutputIt output) const
    {
        string_type input = s;
        std::replace(input.begin(), input.end(), whitespace_forward, whitespace_inverse);
        return _M_bpe.encode(input, output);
    }

    /// Decode a single position-encoded token to the string representation.
    ///
    /// Method replaces all whitespace-replacement unicode code points with a unicode code
    /// point of the regular white space.
    template <std::output_iterator<string_type> OutputIt>
    OutputIt
    decode(index_type id, OutputIt output) const
    {
        string_type s;
        _M_bpe.decode(id, &s);
        std::replace(s.begin(), s.end(), whitespace_inverse, whitespace_forward);

        *output = s;
        ++output;
        return output;
    }

private:
    static constexpr char_type whitespace_forward = U' ';
    static constexpr char_type whitespace_inverse = U'▁';

    Tokenizer _M_bpe;
};


/// A \ref sentence_piece tokenizer that accepts and produces utf-8 encoded strings.
using unicode_sentence_piece = unicode_tokenizer_adaptor<sentence_piece>;


} // namespace text
} // namespace metalchat
