#include "jinja/caps.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "json.h"

#include <array>
#include <iostream>
#include <stdexcept>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/resource.h>
#endif

using json = common_json;

// Execute downloaded templates in a short-lived renderer with its own memory budget.
static bool limit_memory() {
    constexpr auto bytes = 256 * 1024 * 1024;
#ifdef _WIN32
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    limits.ProcessMemoryLimit = bytes;
    const bool ok = job && SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits))
        && AssignProcessToJobObject(job, GetCurrentProcess());
    if (job) {
        CloseHandle(job);
    }
    return ok;
#else
    struct rlimit limits{};
    if (getrlimit(RLIMIT_AS, &limits) != 0) {
        return false;
    }
    if (limits.rlim_cur > bytes) {
        limits.rlim_cur = bytes;
    }
    return setrlimit(RLIMIT_AS, &limits) == 0;
#endif
}

int main() {
    if (!limit_memory()) {
        return 1;
    }
    try {
        std::string input;
        std::array<char, 4096> buffer{};
        while (std::cin) {
            std::cin.read(buffer.data(), buffer.size());
            input.append(buffer.data(), std::cin.gcount());
            if (input.size() > 8 * 1024 * 1024) {
                return 1;
            }
        }
        const auto request = json::parse(input);
        const auto source = request.at("template").get<std::string>();
        const auto & attempts = request.at("attempts");
        if (source.empty() || source.size() > 1024 * 1024 || !attempts.is_array() || attempts.size() > 16) {
            return 1;
        }
        jinja::lexer lexer;
        auto tokens = lexer.tokenize(source);
        auto program = jinja::parse_from_tokens(tokens);
        for (const auto & settings : attempts) {
            json result;
            try {
                jinja::context context(source);
                json variables = {
                    {"messages", json::array({json{{"role", "user"}, {"content", "WildLlama template probe. What is 2 + 2?"}}})},
                    {"bos_token", request.value("bos_token", "")},
                    {"eos_token", request.value("eos_token", "")},
                    {"enable_thinking", settings.at("enable_thinking")},
                    {"add_generation_prompt", true},
                };
                if (settings.contains("reasoning_effort")) {
                    const auto effort = settings.at("reasoning_effort").get<std::string>();
                    jinja::caps_apply_reasoning_effort(context, effort);
                    variables["reasoning_effort"] = effort;
                }
                jinja::global_from_json(context, variables, false);
                jinja::runtime runtime(context);
                const auto output = jinja::runtime::gather_string_parts(runtime.execute(program));
                std::string text;
                for (const auto & part : output->val_str.parts) {
                    if (text.size() + part.val.size() > 128 * 1024) {
                        throw std::runtime_error("render exceeds probe limit");
                    }
                    text += part.val;
                }
                result["prompt"] = std::move(text);
            } catch (const std::exception &) {
                // A rejected level is expected. Never echo the template or an exception into logs.
                result["rejected"] = true;
            }
            std::cout << result.dump() << std::endl;
        }
    } catch (const std::exception &) {
        return 1;
    }
    return 0;
}
