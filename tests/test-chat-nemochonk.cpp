#include "server-chat.h"
#include "server-task.h"
#include "testing.h"

#include <fstream>
#include <iterator>

static server_chat_params options(const std::string & name) {
    std::ifstream file("models/templates/" + name + ".jinja");
    if (!file) {
        throw std::runtime_error("Missing template: " + name);
    }
    const std::string source((std::istreambuf_iterator<char>(file)), {});
    server_chat_params opt{};
    opt.use_jinja = true;
    opt.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    opt.tmpls = common_chat_templates_init(nullptr, source, "<s>", "</s>");
    return opt;
}

static json apply_request(const server_chat_params & opt, json body) {
    std::vector<raw_buffer> files;
    return oaicompat_chat_params_parse(body, opt, files);
}

static json settings(const json & params) {
    const auto prompt = params.at("prompt").get<std::string>();
    const std::string open = "[MODEL_SETTINGS]";
    const auto start = prompt.find(open);
    if (start == std::string::npos || prompt.find(open, start + 1) != std::string::npos) {
        throw std::runtime_error("Expected one settings block: " + prompt);
    }
    const auto pos = start + open.size();
    return json::parse(prompt.substr(pos, prompt.find("[/MODEL_SETTINGS]", pos) - pos));
}

static common_chat_parser_params parser_for(const json & params) {
    common_chat_parser_params p;
    p.format = static_cast<common_chat_format>(params.at("chat_format").get<int>());
    p.generation_prompt = params.at("generation_prompt");
    p.reasoning_format = common_reasoning_format_from_name(params.value("reasoning_format", "auto"));
    p.parse_tool_calls = params.value("parse_tool_calls", false);
    p.parser.load(params.at("chat_parser").get<std::string>());
    return p;
}

// A zero chunk size exercises the non-streaming server path.
static json completion(const common_chat_parser_params & parser, const std::string & text,
                       size_t chunk, stop_type stop, task_response_type type = TASK_RESPONSE_TYPE_OAI_CHAT) {
    task_result_state state(parser);
    json events = json::array();
    if (chunk) {
        for (size_t pos = 0; pos < text.size(); pos += chunk) {
            server_task_result_cmpl_partial part{};
            part.res_type = type;
            part.n_decoded = int(pos / chunk + 1);
            part.content = text.substr(pos, chunk);
            part.update(state);
            if (!state.chat_msg.tool_calls.empty()) {
                throw std::runtime_error("exposed a tool before end of batch");
            }
            const auto data = part.to_json();
            events.insert(events.end(), data.begin(), data.end());
        }
    }

    server_task_result_cmpl_final result{};
    result.res_type = type;
    result.stream = chunk != 0;
    result.content = chunk ? "" : text;
    result.stop = stop;
    result.update(state);
    const auto data = result.to_json();
    if (!chunk) {
        return data;
    }
    events.insert(events.end(), data.begin(), data.end());
    return events;
}

// Reconstruct the Chat Completions message from the actual wire deltas.
static json chat(const common_chat_parser_params & parser, const std::string & text, size_t chunk, stop_type stop) {
    const auto data = completion(parser, text, chunk, stop);
    if (!chunk) {
        return data.at("choices").at(0);
    }
    json choice = { { "finish_reason", nullptr }, { "message", json::object() } };
    auto & msg = choice["message"];
    std::string content;
    std::string reasoning;
    for (const auto & event : data) {
        const auto & item = event.at("choices").at(0);
        const auto & delta = item.at("delta");
        content += json_value(delta, "content", std::string());
        reasoning += json_value(delta, "reasoning_content", std::string());
        if (delta.contains("tool_calls")) {
            for (const auto & call : delta.at("tool_calls")) {
                if (call.at("index") != msg["tool_calls"].size() || call.at("id").empty()) {
                    throw std::runtime_error("invalid tool call index or ID");
                }
                msg["tool_calls"].push_back(call);
            }
        }
        if (!item.at("finish_reason").is_null()) {
            choice["finish_reason"] = item.at("finish_reason");
        }
    }
    msg["content"] = content;
    msg["reasoning_content"] = reasoning;
    return choice;
}

int main() {
    testing t;
    const auto opt = options("mistralai-NemoChonk");
    const auto request = json::parse(R"({"messages":[{"role":"user","content":"Test"}]})");
    const auto schema = json::parse(R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})");
    auto tools = request;
    tools["tools"] = json::parse(R"([{"type":"function","function":{"name":"read","parameters":{
        "type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}])");

    t.test("v15 settings", [&](testing & t) {
        auto body = request;
        t.assert_equal("high", settings(apply_request(opt, body)).at("reasoning_effort"));
        for (const auto * effort : { "low", "high", "max" }) {
            body["reasoning_effort"] = effort;
            t.assert_equal(effort, settings(apply_request(opt, body)).at("reasoning_effort"));
        }
        body["chat_template_kwargs"] = { { "reasoning_effort", "low" } };
        t.assert_equal("low", settings(apply_request(opt, body)).at("reasoning_effort"));
        body.erase("chat_template_kwargs");
        body["reasoning_effort"] = "medium";
        try {
            apply_request(opt, body);
            t.assert_true("invalid effort accepted", false);
        } catch (const std::invalid_argument &) {}
    });

    t.test("v15 structured output", [&](testing & t) {
        auto body = request;
        body["response_format"] = { { "type", "json_schema" }, { "json_schema", { { "schema", schema } } } };
        const auto params = apply_request(opt, body);
        t.assert_equal(schema, settings(params).at("json_schema"));
        t.assert_true(params.at("grammar").get<std::string>().find("```") == std::string::npos);
        t.assert_true(!params.at("grammar_lazy").get<bool>());
        const auto msg = common_chat_parse(R"([THINK]check[/THINK]{"ok":true})", false, parser_for(params));
        t.assert_equal("check", msg.reasoning_content);
        t.assert_equal(R"({"ok":true})", msg.content);
        body["response_format"] = { { "type", "json_object" } };
        t.assert_equal(json::parse(R"({"anyOf":[{"type":"object"},{"type":"array"}]})"),
                       settings(apply_request(opt, body)).at("json_schema"));

        auto resp = json::parse(R"({"input":"Test","reasoning":{"effort":"max"}})");
        resp["text"]["format"] = { { "type", "json_schema" }, { "schema", schema } };
        const auto expected = json{ { "json_schema", schema }, { "reasoning_effort", "max" } };
        t.assert_equal(expected, settings(apply_request(opt, server_chat_convert_responses_to_chatcmpl(resp))));
        body = request;
        body["output_config"] = { { "effort", "max" }, { "format", resp["text"]["format"] } };
        t.assert_equal(expected, settings(apply_request(opt, server_chat_convert_anthropic_to_oai(body, opt))));
    });

    const std::string prefix = "[THINK]check[/THINK]reading";
    const std::string call = R"([TOOL_CALLS]read[ARGS]{"path":"a"})";
    const std::string second = R"([TOOL_CALLS]read[ARGS]{"path":"b} [TOOL_CALLS]"})";
    const auto parser = parser_for(apply_request(opt, tools));
    t.test("tool marker prefixes and inline reasoning", [&](testing & t) {
        auto body = tools;
        body["reasoning_format"] = "none";
        const auto raw = parser_for(apply_request(opt, body));
        for (size_t length = 1; length < call.size(); ++length) {
            const auto cut = call.substr(0, length);
            const auto msg = chat(raw, cut, 1, STOP_TYPE_LIMIT).at("message");
            t.assert_true(!msg.contains("tool_calls"));
            t.assert_equal(cut, msg.at("content"));
        }
        t.assert_equal("", chat(raw, call, 1, STOP_TYPE_EOS).at("message").at("content"));
        t.assert_equal(prefix, chat(raw, prefix + call, 1, STOP_TYPE_EOS).at("message").at("content"));
    });

    t.test("parallel tool results follow call order", [&](testing & t) {
        auto body = tools;
        const auto msg = chat(parser, prefix + call + second, 0, STOP_TYPE_EOS).at("message");
        auto & messages = body["messages"];
        messages.push_back(msg);
        for (int i : { 1, 0 }) {
            messages.push_back({
                { "role", "tool" }, { "tool_call_id", msg.at("tool_calls").at(i).at("id") },
                { "content", i == 0 ? "first" : "second" }
            });
        }
        const auto prompt = apply_request(opt, body).at("prompt").get<std::string>();
        t.assert_true(prompt.find(prefix + "[TOOL_CALLS]read[ARGS]") != std::string::npos);
        t.assert_true(prompt.find("[TOOL_RESULTS]first[/TOOL_RESULTS][TOOL_RESULTS]second[/TOOL_RESULTS]") != std::string::npos);
    });

    t.test("parallel calls and invalid batches at different chunk sizes", [&](testing & t) {
        for (size_t chunk : { 0, 1, 6, 128 }) {
            const auto valid = chat(parser, prefix + call + second, chunk, STOP_TYPE_EOS);
            t.assert_equal("tool_calls", valid.at("finish_reason"));
            const auto & msg = valid.at("message");
            t.assert_equal("check", msg.at("reasoning_content"));
            t.assert_equal("reading", msg.at("content"));
            const auto & calls = msg.at("tool_calls");
            t.assert_equal(size_t(2), calls.size());
            t.assert_true(calls.at(0).at("id") != calls.at(1).at("id"));
            t.assert_equal("read", calls.at(0).at("function").at("name"));
            t.assert_equal(R"({"path":"b} [TOOL_CALLS]"})", calls.at(1).at("function").at("arguments"));

            for (const std::string & invalid : { std::string("[TOOL_CALLS]other[ARGS]{}"),
                                               std::string(R"([TOOL_CALLS]read[ARGS]{path:"a"})"),
                                               std::string(R"([TOOL_CALLS]read[ARGS]{"path":"\q"})"),
                                               std::string("[TOOL_CALLS]read[ARGS][]"),
                                               call + "trailing", call + second.substr(0, second.size() - 1) }) {
                const auto out = chat(parser, prefix + invalid, chunk, STOP_TYPE_EOS);
                t.assert_equal("stop", out.at("finish_reason"));
                t.assert_true(!out.at("message").contains("tool_calls"));
                t.assert_equal("check", out.at("message").at("reasoning_content"));
                t.assert_equal("reading" + invalid, out.at("message").at("content"));
            }
            for (const auto & cut : { call, call.substr(0, 8), call.substr(0, call.size() - 2),
                                      call + second.substr(0, second.size() - 1) }) {
                const auto out = chat(parser, prefix + cut, chunk, STOP_TYPE_LIMIT);
                t.assert_equal("length", out.at("finish_reason"));
                t.assert_true(!out.at("message").contains("tool_calls"));
                t.assert_equal("reading" + cut, out.at("message").at("content"));
            }
        }
    });

    t.test("tool choice and schema with tools", [&](testing & t) {
        auto body = tools;
        body["parallel_tool_calls"] = false;
        body["tool_choice"] = "required";
        const auto required = apply_request(opt, body);
        t.assert_equal(false, required.at("grammar_lazy"));
        t.assert_equal("tool_calls", chat(parser_for(required), call, 1, STOP_TYPE_EOS).at("finish_reason"));
        t.assert_equal("stop", chat(parser_for(required), call + call, 1, STOP_TYPE_EOS).at("finish_reason"));
        body["tool_choice"] = "none";
        const auto none = apply_request(opt, body);
        t.assert_true(none.at("prompt").get<std::string>().find("[AVAILABLE_TOOLS]") == std::string::npos);
        t.assert_equal(call, chat(parser_for(none), call, 1, STOP_TYPE_EOS).at("message").at("content"));
        body["tool_choice"] = "auto";
        body["json_schema"] = schema;
        const auto combined = apply_request(opt, body);
        t.assert_equal(schema, settings(combined).at("json_schema"));
        t.assert_equal(false, combined.at("grammar_lazy"));
        const auto both = parser_for(combined);
        t.assert_equal("tool_calls", chat(both, call, 1, STOP_TYPE_EOS).at("finish_reason"));
        t.assert_equal(R"({"ok":true})", chat(both, R"({"ok":true})", 1, STOP_TYPE_EOS).at("message").at("content"));
    });

    t.test("Responses and Messages final events", [&](testing & t) {
        for (const auto stop : { STOP_TYPE_LIMIT, STOP_TYPE_EOS }) {
            const bool cut = stop == STOP_TYPE_LIMIT;
            const auto input = prefix + (cut ? call.substr(0, call.size() - 1) : call);
            const auto resp = completion(parser, input, 0, stop, TASK_RESPONSE_TYPE_OAI_RESP);
            const auto events = completion(parser, input, 1, stop, TASK_RESPONSE_TYPE_OAI_RESP);
            const auto & last = events.back();
            t.assert_equal(cut ? "response.incomplete" : "response.completed", last.at("event"));
            t.assert_equal(cut ? "incomplete" : "completed", resp.at("status"));
            t.assert_equal(resp.at("status"), last.at("data").at("response").at("status"));
            int args = 0;
            for (const auto & event : events) {
                args += event.at("event") == "response.function_call_arguments.delta";
            }
            t.assert_equal(cut ? 0 : 1, args);
            const auto anthropic = completion(parser, input, 0, stop, TASK_RESPONSE_TYPE_ANTHROPIC);
            t.assert_equal(cut ? "max_tokens" : "tool_use", anthropic.at("stop_reason"));
            const auto stream = completion(parser, input, 1, stop, TASK_RESPONSE_TYPE_ANTHROPIC);
            int blocks = 0;
            for (const auto & event : stream) {
                blocks += event.at("event") == "content_block_start";
            }
            t.assert_equal(cut ? 2 : 3, blocks);
        }
    });

    t.test("Ministral v13 unchanged", [&](testing & t) {
        const auto legacy = options("mistralai-Ministral-3-14B-Reasoning-2512");
        auto body = request;
        body["json_schema"] = schema;
        const auto before = apply_request(legacy, body);
        body["reasoning_effort"] = "max";
        const auto after = apply_request(legacy, body);
        t.assert_equal(before.at("prompt"), after.at("prompt"));
        t.assert_equal(int(COMMON_CHAT_FORMAT_PEG_NATIVE), after.at("chat_format").get<int>());
        t.assert_true(after.at("grammar").get<std::string>().find("```json") != std::string::npos);
        body["output_config"] = { { "effort", "max" } };
        t.assert_true(!server_chat_convert_anthropic_to_oai(body, legacy).contains("output_config"));
    });

    return t.summary();
}
