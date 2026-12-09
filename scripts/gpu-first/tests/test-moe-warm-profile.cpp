#include "llama-moe-warm-profile.h"

#undef NDEBUG
#include <cassert>
#include <limits>
#include <string>

int main() {
    using namespace llama_moe_warm;

    const std::string header = "wildllama-expert-warm-v1 2 4 32768 ";
    const auto ranked = parse(header + "3\n0 2 12288\n1 3 8192\n0 0 12288\n", 2, 4);
    assert(ranked.budget == 32768 && ranked.ranked.size() == 3);
    assert(ranked.ranked[0].layer == 0 && ranked.ranked[0].id == 2 && ranked.ranked[0].bytes == 12288);
    assert(parse(header + "2\n0 2 12288\n0 2 12288\n", 2, 4).ranked.empty());
    assert(parse(header + "1\n0 4 12288\n", 2, 4).ranked.empty());
    assert(parse(header + "2\n0 2 12288\n", 2, 4).ranked.empty());
    assert(parse(header + "1\n0 2 -1\n", 2, 4).ranked.empty());
    assert(parse(header + "1\n0 2 12288\nextra\n", 2, 4).ranked.empty());
    assert(parse(header + "1\n0 2 12288\n", 2, 5).ranked.empty());
    assert(parse(header + "4097\n", 2, 4).ranked.empty());
    assert(parse(std::string(max_profile_bytes + 1, ' '), 2, 4).ranked.empty());

    const std::vector<layer> banks{
        {{{1, 69 * 4096, 16384, 4096}, {0, 16 * 4096 + 1, 16384, 4096}, {1, 73 * 4096, 16384, 4096}}},
        {{{0, 32 * 4096, 16384, 4096}, {0, 40 * 4096, 16384, 4096}, {}}},
    };
    const auto selected = make_plan(ranked, banks, 24576, 4096);
    assert(selected.bundles == 2 && selected.reads.size() == 5);
    assert(selected.bytes == 20480 && selected.charge == 24576);
    assert(selected.reads[0].layer == 0 && selected.reads[0].part == 1 && selected.reads[0].offset == 8192);
    assert(selected.reads[1].layer == 1 && selected.reads[1].part == 0 && selected.reads[1].offset == 12288);
    assert(selected.reads[4].layer == 0 && selected.reads[4].part == 2 && selected.reads[4].offset == 8192);

    // A hot bundle whose page-aligned charge does not fit cannot stage any
    // projections. The next eligible bundle can still fit in the budget.
    const auto smaller = make_plan(ranked, banks, 12288, 4096);
    assert(smaller.bundles == 1 && smaller.reads.size() == 2 && smaller.charge == 8192);
    assert(smaller.reads[0].layer == 1 && smaller.reads[1].layer == 1);
    assert(make_plan(ranked, banks, 1, 4096).reads.empty());
    assert(make_plan(ranked, banks, 32768, 0).reads.empty());
    auto limited = ranked;
    limited.budget = 8191;
    assert(make_plan(limited, banks, 32768, 4096).reads.empty());

    auto incomplete = banks;
    incomplete[0][1] = {};
    incomplete[1][1] = {0, 40 * 4096, 12288, 4096};
    assert(make_plan(ranked, incomplete, 32768, 4096).reads.empty());
    incomplete[1][1] = {0, std::numeric_limits<size_t>::max() - 4096, 16384, 4096};
    assert(make_plan(ranked, incomplete, 32768, 4096).reads.empty());

    auto mismatched = ranked;
    mismatched.ranked = {{0, 2, 8192}, {1, 3, 12288}};
    assert(make_plan(mismatched, banks, 32768, 4096).reads.empty());
}
