#include "models/edge0_35b/qwen4_text.h"
#include <stdexcept>

namespace edge0::models::edge0_35b {
TextDescription qwen4_describe_text() {
    TextDescription result{"fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f",
                           "gpt2", "qwen4", false, false, true};
    result.thinking = result.thinking_enabled = true;
    return result;
}

TextResult qwen4_text_format(const std::vector<Message> &messages, const TextOptions &options) {
    if (!options.tools.empty()) throw std::invalid_argument("Qwen4 text mode does not support tools");
    TextResult result;
    result.thinking = options.thinking.value_or(false);
    auto add = [&](std::string s, bool protocol = true) {
        result.fragments.push_back({std::move(s), protocol});
    };
    auto trimmed = [](const std::string &s) {
        const auto i = s.find_first_not_of(" \t\r\n\f\v");
        return i == std::string::npos ? std::string{} : s.substr(i, s.find_last_not_of(" \t\r\n\f\v") - i + 1);
    };
    std::size_t last_user = messages.size();
    for (std::size_t i = 0; i < messages.size(); ++i)
        if (messages[i].role == "user") last_user = i;
    if (last_user == messages.size()) throw std::invalid_argument("no user query");
    add(std::string("<|im_start|>system\nReasoning effort is set to ") +
        (result.thinking ? "high" : "off") + ".<|im_end|>\n");
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const auto &m = messages[i];
        if (!m.tool_calls.empty() || (m.role != "user" && m.role != "assistant" && m.role != "system"))
            throw std::invalid_argument("unsupported Qwen4 message");
        add("<|im_start|>" + m.role + "\n");
        if (m.role == "assistant") {
            add("<think>");
            if (m.reasoning_content && (options.preserve_thinking.value_or(true) || i >= last_user))
                add(trimmed(*m.reasoning_content), false);
            add("</think>");
            add(trimmed(m.content), false);
        } else add(m.content, false);
        add("<|im_end|>\n");
    }
    add("<|im_start|>assistant\n<think>");
    if (!result.thinking) add("</think>");
    return result;
}
}
