#pragma once

#include <boost/property_tree/json_parser.hpp>
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace apc_replay {

using Tree = boost::property_tree::ptree;
using Word = unsigned __int128;

inline std::string catalog_key(std::string path)
{
    std::replace(path.begin(), path.end(), '\\', '/');
    if (path.size() > 2 && path[1] == ':')
        path = "/mnt/" + std::string(1, char(std::tolower(static_cast<unsigned char>(path[0])))) + path.substr(2);
    return std::filesystem::path(path).lexically_normal().generic_string();
}

inline Word ring_word(const std::string& text)
{
    // property_tree preserves the decimal lexeme, including values above uint64.
    const bool negative = !text.empty() && text.front() == '-';
    const size_t first = negative ? 1 : 0;
    if (text.size() <= first)
        throw std::runtime_error("Empty APC ring word");
    Word result = 0;
    for (size_t i = first; i < text.size(); ++i) {
        const unsigned digit = unsigned(static_cast<unsigned char>(text[i])) - '0';
        if (digit > 9)
            throw std::runtime_error("Expected a decimal APC ring word");
        result = result * 10 + digit;
    }
    return negative ? Word(0) - result : result;
}

inline void append_words(std::vector<Word>& dest, const Tree& record, const char* field, size_t count)
{
    const auto& array = record.get_child(field);
    if (array.size() != count)
        throw std::runtime_error(std::string("Wrong APC material width: ") + field);
    for (const auto& word : array) {
        if (!word.first.empty() || !word.second.empty())
            throw std::runtime_error(std::string("Invalid APC material array: ") + field);
        dest.push_back(ring_word(word.second.data()));
    }
}

} // namespace apc_replay
