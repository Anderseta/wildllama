import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


MODULE = Path(__file__).resolve().parents[1] / "replay-expert-cache.py"
SPEC = importlib.util.spec_from_file_location("replay_expert_cache", MODULE)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def route(sequence, layer, experts, size=1, tokens=1, k=None, model=0):
    return {"kind": "route", "seq": sequence, "model": model, "eval": sequence,
            "layer": layer, "tokens": tokens, "k": k or len(experts) // tokens,
            "bytes": size, "experts": experts}


class CacheReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "trace.jsonl"

    def tearDown(self):
        self.temp.cleanup()

    def trace(self, records, end=True, truncated=False):
        values = [{"kind": "header", "version": 1, "unit": "expert_bundle", "scope": "runner_shared"}, *records]
        if end:
            values.append({"kind": "end", "routes": len(records), "truncated": truncated})
        self.path.write_text("".join(json.dumps(value) + "\n" for value in values), encoding="utf8")

    def test_placement_pins_costly_layers_and_preserves_weight_bytes(self):
        records = []
        for step in range(12):
            for layer, size in enumerate([4, 8, 4, 8]):
                value = step % 4 if layer in (0, 3) else 0
                record = route(len(records) + 1, layer, [value], size=size)
                record["eval"] = step
                records.append(record)
        self.trace(records)
        plan = replay.plan_placement(self.path, 4, 2, 4, 24)
        self.assertEqual(plan["slots_per_layer"], 2)
        self.assertEqual(plan["resident_layers"], [0, 3])
        self.assertEqual(plan["host_layers"], [1, 2])
        self.assertEqual(plan["decode_evaluations"], 12)
        self.assertLess(plan["selected_shadow_miss_bytes"], plan["baseline_shadow_miss_bytes"])
        self.assertIn("(1|2)", plan["override_tensor"])
        full = replay.plan_placement(self.path, 4, 2, 4, 1000)
        self.assertEqual(full["slots_per_layer"], 4)
        with self.assertRaisesRegex(ValueError, "one slot"):
            replay.plan_placement(self.path, 4, 2, 4, 1)

    def test_placement_uses_split_prefill_as_warmup_only(self):
        prefill = route(1, 0, [0, 1, 2], tokens=3)
        self.trace([prefill, route(2, 0, [0]), {**route(3, 1, [1]), "eval": 2}])
        plan = replay.plan_placement(self.path, 2, 1, 4, 2)
        self.assertEqual(plan["decode_evaluations"], 1)
        self.assertEqual(plan["baseline_shadow_miss_bytes"], 1)
        self.trace([prefill])
        with self.assertRaisesRegex(ValueError, "no complete"):
            replay.plan_placement(self.path, 2, 1, 4, 2)

    def test_placement_rejects_partial_or_mixed_model_coverage(self):
        a = route(1, 0, [0])
        b = {**route(2, 1, [0]), "eval": a["eval"]}
        self.trace([a, b], end=False)
        with self.assertRaisesRegex(ValueError, "no end record"):
            replay.plan_placement(self.path, 2, 1, 4, 4)
        for other, error in [({**b, "model": 1}, "single model"), ({**b, "layer": 0}, "single model"),
                             ({**b, "eval": 2}, "every layer"), ({**b, "experts": [4]}, "expert count")]:
            self.trace([a, other])
            with self.assertRaisesRegex(ValueError, error):
                replay.plan_placement(self.path, 2, 1, 4, 4)
        self.trace([a, b])
        self.assertEqual(replay.plan_placement(self.path, 2, 1, 4, 4)["host_layers"], [0])

    def test_warm_profile_ranks_per_expert_and_excludes_prefill_and_large_bundles(self):
        self.trace([route(1, 0, [1, 1], size=4096, tokens=2),
                    route(2, 0, [0, 0, 2], size=4096),
                    route(3, 0, [0], size=4096),
                    route(4, 1, [2], size=8192),
                    route(5, 2, [1], size=2 * 1024**2)])
        encoded = replay.learn_warm_profile(self.path, 3, 4, 1)
        self.assertEqual(encoded, "wildllama-expert-warm-v1 3 4 1048576 3\n0 0 4096\n0 2 4096\n1 2 8192\n")

    def test_warm_profile_rejects_invalid_and_incomplete_traces(self):
        good = route(1, 0, [0], size=4096)
        self.trace([good], end=False)
        with self.assertRaisesRegex(ValueError, "no end record"):
            replay.learn_warm_profile(self.path, 2, 4, 1)
        for other, message in [(route(2, 1, [0], model=1), "one model"),
                               (route(2, 0, [4]), "expert counts"),
                               (route(2, 0, [1], size=8192), "byte size changed")]:
            self.trace([good, other])
            with self.assertRaisesRegex(ValueError, message):
                replay.learn_warm_profile(self.path, 2, 4, 1)
        self.trace([route(1, 0, [0, 1], tokens=2)])
        with self.assertRaisesRegex(ValueError, "no single-token"):
            replay.learn_warm_profile(self.path, 2, 4, 1)

    def test_read_rejects_missing_or_truncated_end_unless_explicit(self):
        records = [route(1, 0, [3])]
        self.trace(records, end=False)
        with self.assertRaisesRegex(ValueError, "no end record"):
            list(replay.read_trace(self.path))
        self.assertEqual(list(replay.read_trace(self.path, True)), records)
        self.trace(records, truncated=True)
        with self.assertRaisesRegex(ValueError, "truncated"):
            list(replay.read_trace(self.path))
        self.assertEqual(list(replay.read_trace(self.path, True)), records)

    def test_malformed_record_is_not_treated_as_partial_capture(self):
        self.trace([route(1, 0, [3])], end=False)
        with self.path.open("a", encoding="utf8") as stream:
            stream.write('{"kind":"route"')
        with self.assertRaisesRegex(ValueError, "Malformed"):
            list(replay.read_trace(self.path, True))

    def test_routes_are_deduplicated_only_within_the_same_transfer_batch(self):
        simulation = replay.Replay(4, 0, "lru")
        simulation.route(route(1, 0, [0, 1, 0, 1], size=2, tokens=2))
        self.assertEqual(simulation.h2d_bytes, 4)
        self.assertEqual(simulation.ssd_bytes, 4)
        simulation.route(route(2, 0, [0, 1], size=2))
        self.assertEqual(simulation.h2d_bytes, 4)
        self.assertEqual(simulation.gpu.hits, 2)

    def test_ram_hits_avoid_ssd_but_still_require_upload(self):
        simulation = replay.Replay(2, 6, "lru")
        for sequence, expert in enumerate([0, 1, 2, 0], 1):
            simulation.route(route(sequence, 0, [expert], size=2))
        self.assertEqual(simulation.h2d_bytes, 8)
        self.assertEqual(simulation.ssd_bytes, 6)
        self.assertEqual(simulation.ram.hits, 1)

    def test_lru_cycle_and_frequency_admission_have_different_traffic(self):
        lru = replay.Replay(2, 0, "lru")
        admitted = replay.Replay(2, 0, "admission")
        # A recurring pair with one-use scanning traffic between repetitions.
        accesses = [0, 1, 0, 1, 2, 3, 4, 5, 0, 1]
        for sequence, expert in enumerate(accesses, 1):
            record = route(sequence, 0, [expert])
            lru.route(record)
            admitted.route(record)
        self.assertEqual(lru.gpu.hits, 2)
        self.assertEqual(admitted.gpu.hits, 4)
        self.assertLess(admitted.h2d_bytes, lru.h2d_bytes)
        self.assertEqual(admitted.gpu.used, 2)

    def test_byte_budgets_handle_oversized_experts_and_protected_batches(self):
        cache = replay.ExpertCache(3, "slru")
        cache.access_batch({"a": 1}, 2)
        cache.access_batch({"a": 1, "b": 1}, 2)
        self.assertIn("a", cache)
        self.assertNotIn("b", cache)
        self.assertEqual(cache.used, 2)
        cache.access_batch({"oversized": 1}, 4)
        self.assertEqual(cache.used, 2)
        self.assertEqual(cache.bypasses, 2)

    def test_layers_and_model_identities_do_not_alias(self):
        simulation = replay.Replay(6, 0, "lru")
        for record in [route(1, 0, [3]), route(2, 1, [3]), route(3, 0, [3], model=1)]:
            simulation.route(record)
        self.assertEqual(simulation.gpu.misses, 3)
        simulation.route(route(4, 0, [3]))
        self.assertEqual(simulation.gpu.hits, 1)
        with self.assertRaisesRegex(ValueError, "byte size changed"):
            simulation.route(route(5, 0, [3], size=2))

    def test_zero_capacity_never_allocates_cache_bytes(self):
        simulation = replay.Replay(0, 0, "slru")
        for sequence in range(1, 4):
            simulation.route(route(sequence, 0, [7], size=9))
        self.assertEqual((simulation.gpu.used, simulation.ram.used), (0, 0))
        self.assertEqual((simulation.ssd_bytes, simulation.h2d_bytes), (27, 27))

    def test_complete_trace_detects_count_schema_and_sequence_errors(self):
        for invalid in [route(1, 0, [-1]), route(1, -1, [0]), route(1, 0, [0], tokens=2),
                        {**route(1, 0, [0]), "bytes": True}]:
            self.trace([invalid])
            with self.assertRaises(ValueError):
                list(replay.read_trace(self.path))
        self.trace([route(2, 0, [0]), route(1, 0, [0])])
        with self.assertRaisesRegex(ValueError, "sequence"):
            list(replay.read_trace(self.path))
        self.trace([route(2, 0, [0])])
        with self.assertRaisesRegex(ValueError, "missing sequence"):
            list(replay.read_trace(self.path))
        self.trace([route(1, 0, [0])])
        content = self.path.read_text(encoding="utf8").replace('"routes": 1', '"routes": 2')
        self.path.write_text(content, encoding="utf8")
        with self.assertRaisesRegex(ValueError, "route count"):
            list(replay.read_trace(self.path))

    def test_overlap_uses_separate_traces_and_counts_wrong_predictions(self):
        size = 1024**2
        def sequence(experts):
            records = []
            for evaluation, expert in enumerate(experts, 1):
                records.extend([{**route(2 * evaluation - 1, 0, [0], size), "eval": evaluation},
                                {**route(2 * evaluation, 1, [expert], size), "eval": evaluation}])
            return records
        self.trace(sequence([7, 7, 7]))
        with self.assertRaisesRegex(ValueError, "different traces"):
            replay.replay(self.path, [4], 4, ["lru"], overlap=(self.path, 2000, 1000, 1000))
        training = self.path.with_name("training.jsonl")
        self.path.rename(training)
        self.trace(sequence([1, 7]))
        result = replay.replay(self.path, [4], 4, ["lru"], overlap=(training, 2000, 1000, 1000))["results"][0]
        for link in ("pcie", "ssd"):
            self.assertEqual(result["lookahead"][link], {"early_bytes": 2 * size, "timely_demand_bytes": size,
                "wasted_bytes": size, "uncovered_demand_bytes": 2 * size, "total_transfer_bytes": 4 * size})
        self.assertEqual(result["lookahead"]["correct"], 1)
        self.assertEqual(replay.OverlapReplay.train(sequence([1, 2, 1])), {})
        self.assertEqual(replay.OverlapReplay.train(sequence([7, 7])), {})

    def test_overlap_separates_ram_hits_from_pcie_and_never_evicts(self):
        size = 1024**2
        model, layer, expert = 0, 1, 11
        transitions = {(model, 0, 2): (layer, expert, size)}
        source = route(1, 0, [2], size)
        dest = {**route(2, 1, [expert], size), "eval": source["eval"]}
        key = (model, layer, expert)
        for budget, window, covered in [(size, 1000, size), (0, 1000, 0), (size, 999, 0)]:
            simulation = replay.Replay(budget, size, "lru")
            simulation.ram.access_batch({key: 1}, size)
            predictor = replay.OverlapReplay(transitions, window, 1, 1000)
            predictor.predict(source, simulation)
            predictor.score(dest, *simulation.route(dest))
            result = predictor.summary(simulation)
            self.assertEqual(result["ssd"]["total_transfer_bytes"], 0)
            self.assertEqual(result["pcie"]["timely_demand_bytes"], covered)
            self.assertEqual(result["pcie"]["total_transfer_bytes"], size)
            self.assertEqual((simulation.gpu.evictions, simulation.ram.evictions), (0, 0))

    def test_overlap_never_credits_a_later_evaluation_or_model(self):
        simulation = replay.Replay(32768, 32768, "lru")
        prediction = replay.OverlapReplay({(0, 0, 1): (1, 2, 4096)}, 100, 100, 100)
        for request in [route(2, 1, [2], 4096), {**route(2, 1, [2], 4096, model=1), "eval": 1}]:
            prediction.predict(route(1, 0, [1], 4096), simulation)
            prediction.score(request, {(request["model"], 1, 2)}, {(request["model"], 1, 2)})
        self.assertEqual(prediction.covered, [0, 0])
        self.assertEqual(prediction.issued, [8192, 8192])

    def test_replay_grid_uses_mib_and_reports_no_throughput_prediction(self):
        self.trace([route(1, 0, [0, 1], size=1024**2), route(2, 0, [0, 1], size=1024**2)])
        result = replay.replay(self.path, [1, 2], 1, ["lru", "slru"])
        self.assertEqual(len(result["results"]), 4)
        large = result["results"][2]
        self.assertEqual(large["gpu"]["capacity_bytes"], 2 * 1024**2)
        self.assertEqual(large["gpu"]["byte_hit_ratio"], .5)
        self.assertIn("tokens/s", result["limitations"][0])


if __name__ == "__main__":
    unittest.main()
