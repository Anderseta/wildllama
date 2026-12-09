#!/usr/bin/env python3
"""Replay optional WildLlama expert traces without loading model weights.

Models a unified cache of complete gate/up/down expert bundles. Native layout
banks, compute, CUDA synchronization and disk latency are deliberately not
simulated. The result is a byte-traffic estimate, never a tokens/s prediction.
"""
from collections import Counter, OrderedDict
from itertools import groupby
import argparse
import json
from pathlib import Path
import sys


def integer(value, name, minimum=0, maximum=(1 << 64) - 1):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"Invalid {name}")
    return value


def read_trace(path, allow_incomplete=False):
    """Validate and stream records; malformed JSON is never silently skipped."""
    header = end = None
    count = sequence = 0
    with Path(path).open(encoding="utf8") as stream:
        for number, line in enumerate(iter(lambda: stream.readline(1024 * 1024 + 1), ""), 1):
            if len(line) > 1024 * 1024:
                raise ValueError(f"Oversized trace record at line {number}")
            try:
                record = json.loads(line)
            except ValueError as error:
                raise ValueError(f"Malformed trace record at line {number}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Expected object at line {number}")
            if end is not None:
                raise ValueError("Data follows the end record")
            if header is None:
                if record != {"kind": "header", "version": 1, "unit": "expert_bundle", "scope": "runner_shared"}:
                    raise ValueError("Unsupported trace header")
                header = record
                continue
            if record.get("kind") == "end":
                end = record
                integer(end.get("routes"), "end route count")
                if end["routes"] != count:
                    raise ValueError("End record disagrees with recorded route count")
                if not isinstance(end.get("truncated"), bool):
                    raise ValueError("Invalid truncation flag")
                if (end["truncated"] or end.get("io_error")) and not allow_incomplete:
                    raise ValueError("Trace was truncated; use --allow-incomplete for a partial estimate")
                if not end["truncated"] and sequence != count:
                    raise ValueError("Complete trace has missing sequence records")
                continue
            if record.get("kind") != "route":
                raise ValueError(f"Unknown record at line {number}")
            current = integer(record.get("seq"), "sequence", 1)
            if current <= sequence:
                raise ValueError("Trace sequence is not strictly increasing")
            sequence = current
            for key in ("model", "eval"):
                integer(record.get(key), key)
            integer(record.get("layer"), "layer", maximum=(1 << 31) - 1)
            integer(record.get("bytes"), "expert bytes", 1)
            tokens = integer(record.get("tokens"), "tokens", 1, 65536)
            k = integer(record.get("k"), "k", 1, 65536)
            experts = record.get("experts")
            if not isinstance(experts, list) or len(experts) > 65536 or len(experts) != tokens * k:
                raise ValueError("Expert count differs from tokens times k")
            for expert in experts:
                integer(expert, "expert", maximum=(1 << 31) - 1)
            count += 1
            yield record
    if header is None:
        raise ValueError("Empty trace")
    if end is None and not allow_incomplete:
        raise ValueError("Trace has no end record; use --allow-incomplete after an interrupted runner")


class ExpertCache:
    """Byte-bounded LRU/SLRU with optional decaying frequency admission."""
    def __init__(self, capacity, policy):
        if policy not in {"lru", "slru", "admission"}:
            raise ValueError("Unknown cache policy")
        integer(capacity, "cache capacity")
        self.capacity, self.policy = capacity, policy
        self.probation, self.protected = OrderedDict(), OrderedDict()
        self.used = self.protected_bytes = 0
        self.frequency = Counter()
        self.accesses = self.hits = self.misses = self.hit_bytes = self.miss_bytes = 0
        self.bypasses = self.evictions = 0
        self.frequency_observations = 0

    def __contains__(self, key):
        return key in self.probation or key in self.protected

    def remove(self, key):
        if key in self.protected:
            size = self.protected.pop(key)
            self.protected_bytes -= size
        else:
            size = self.probation.pop(key, 0)
        self.used -= size
        return size

    def touch(self, key):
        if self.policy == "lru":
            self.probation.move_to_end(key)
            return
        if key in self.protected:
            self.protected.move_to_end(key)
        else:
            size = self.probation.pop(key)
            self.protected[key] = size
            self.protected_bytes += size
        while self.protected_bytes > self.capacity // 2 and self.protected:
            old, size = self.protected.popitem(last=False)
            self.protected_bytes -= size
            self.probation[old] = size

    def observe(self, requests):
        if self.policy != "admission":
            return
        self.frequency.update(requests)
        self.frequency_observations += sum(requests.values())
        if self.frequency_observations >= 65536:
            self.frequency = Counter({key: count // 2 for key, count in self.frequency.items() if count >= 2})
            self.frequency_observations = 0

    def admit(self, key, size, protected_keys):
        if size > self.capacity:
            self.bypasses += 1
            return False
        candidates, available = [], self.capacity - self.used
        for segment in (self.probation, self.protected):
            for victim, victim_size in segment.items():
                if available >= size:
                    break
                if victim in protected_keys:
                    continue
                candidates.append(victim)
                available += victim_size
            if available >= size:
                break
        if available < size:
            self.bypasses += 1
            return False
        if self.policy == "admission" and candidates:
            # Weights have a byte-proportional miss cost, so reuse frequency is
            # the saved-transfer benefit per resident byte. Ties bypass scans.
            candidate_score = self.frequency[key]
            victim_score = sum(self.frequency[victim] * self.size(victim) for victim in candidates) / sum(self.size(victim) for victim in candidates)
            if candidate_score <= victim_score:
                self.bypasses += 1
                return False
        for victim in candidates:
            self.remove(victim)
            self.evictions += 1
        self.probation[key] = size
        self.used += size
        return True

    def size(self, key):
        return self.protected.get(key, self.probation.get(key, 0))

    def access_batch(self, requests, size):
        """One demand per unique expert; repeated prompt rows add reuse weight."""
        self.observe(requests)
        already_present = {key for key in requests if key in self}
        missing = []
        for key in requests:
            self.accesses += 1
            if key in already_present:
                if self.size(key) != size:
                    raise ValueError("A cached expert changed its byte size")
                self.hits += 1
                self.hit_bytes += size
                self.touch(key)
            else:
                self.misses += 1
                self.miss_bytes += size
                missing.append(key)
        protected_keys = set(already_present)
        for key in missing:
            if self.admit(key, size, protected_keys):
                protected_keys.add(key)
        assert 0 <= self.used <= self.capacity
        return missing

    def summary(self):
        demand = self.hit_bytes + self.miss_bytes
        return {"capacity_bytes": self.capacity, "resident_bytes": self.used,
                "requests": self.accesses, "hits": self.hits, "misses": self.misses,
                "hit_bytes": self.hit_bytes, "miss_bytes": self.miss_bytes,
                "byte_hit_ratio": self.hit_bytes / demand if demand else 0,
                "evictions": self.evictions, "bypasses": self.bypasses}


class Replay:
    def __init__(self, vram_bytes, ram_bytes, policy):
        self.gpu = ExpertCache(vram_bytes, policy)
        self.ram = ExpertCache(ram_bytes, policy)
        self.policy = policy
        self.routes = self.ssd_bytes = self.h2d_bytes = 0
        self.layer_cost = {}
        self.layer_stats = {}

    def route(self, record):
        model, layer, size = record["model"], record["layer"], record["bytes"]
        identity = (model, layer)
        if self.layer_cost.setdefault(identity, size) != size:
            raise ValueError("Layer expert byte size changed within one model identity")
        requests = Counter((model, layer, expert) for expert in record["experts"])
        missing_gpu = self.gpu.access_batch(requests, size)
        missing_ram = self.ram.access_batch(Counter({key: requests[key] for key in missing_gpu}), size)
        self.h2d_bytes += len(missing_gpu) * size
        self.ssd_bytes += len(missing_ram) * size
        layer_stats = self.layer_stats.setdefault(identity, {"routes": 0, "h2d_bytes": 0, "ssd_bytes": 0})
        layer_stats["routes"] += 1
        layer_stats["h2d_bytes"] += len(missing_gpu) * size
        layer_stats["ssd_bytes"] += len(missing_ram) * size
        self.routes += 1
        return missing_gpu, missing_ram

    def summary(self):
        return {"policy": self.policy, "routes": self.routes,
                "h2d_bytes": self.h2d_bytes, "ssd_bytes": self.ssd_bytes,
                "gpu": self.gpu.summary(), "ram": self.ram.summary(),
                "layers": [{"model": model, "layer": layer, **value}
                           for (model, layer), value in sorted(self.layer_stats.items())]}


class OverlapReplay:
    """One speculative bundle, one layer ahead. Expired reservations never evict demand data."""
    def __init__(self, transitions, window_us, ssd_mib_s, pcie_mib_s):
        self.transitions = transitions
        self.window_us = window_us
        self.rates = [rate * 1024**2 / 1e6 for rate in (ssd_mib_s, pcie_mib_s)]
        self.pending = None
        self.issued = [0, 0]
        self.covered = [0, 0]
        self.correct = self.proposals = self.denied_space = self.denied_time = 0

    @staticmethod
    def train(records):
        # Freeze training before opening the evaluation trace. No prompt or
        # sampled tokens are needed: count the most frequent next-layer expert.
        candidates, samples = {}, Counter()
        previous = None
        keys = 0
        for record in records:
            if (previous is not None and previous["tokens"] == record["tokens"] == 1
                    and (previous["model"], previous["eval"]) == (record["model"], record["eval"])
                    and previous["layer"] < record["layer"]):
                source = (previous["model"], previous["layer"], previous["experts"][0])
                samples[source] += 1
                counts = candidates.setdefault(source, Counter())
                for expert in set(record["experts"]):
                    proposal = (record["layer"], expert, record["bytes"])
                    if proposal not in counts:
                        keys += 1
                        if keys > 65536:
                            raise ValueError("Overlap training exceeds 65536 layer/expert entries")
                    counts[proposal] += 1
            previous = record
        result = {}
        for source, counts in candidates.items():
            # A deterministic tie-break independent of trace serialization.
            proposal = min(counts, key=lambda key: (-counts[key], key))
            if samples[source] >= 3 and counts[proposal] * 5 >= samples[source] * 4:
                result[source] = proposal
        return result

    def score(self, record, missing_gpu, missing_ram):
        if self.pending:
            key, evaluation, size, early_ssd, early_pcie = self.pending
            if (record["eval"] == evaluation and record["bytes"] == size
                    and record["tokens"] == 1 and key in missing_gpu):
                self.correct += 1
                self.covered[0] += early_ssd if key in missing_ram else 0
                self.covered[1] += early_pcie
        self.pending = None

    def predict(self, record, cache):
        proposal = self.transitions.get((record["model"], record["layer"], record["experts"][0]))
        if record["tokens"] != 1 or proposal is None:
            return
        layer, expert, size = proposal
        key = (record["model"], layer, expert)
        if key in cache.gpu:
            return
        # Capacity is measured after this route. A speculative reservation
        # can never replace a demand entry. Budget the two links serially.
        host_hit = key in cache.ram
        ssd = 0 if host_hit else size
        room_ram = cache.ram.capacity - cache.ram.used
        room_gpu = cache.gpu.capacity - cache.gpu.used
        if (ssd and room_ram < size) or (not ssd and room_gpu < size):
            self.denied_space += 1
            return
        ssd_us = ssd / self.rates[0]
        if ssd_us > self.window_us:
            self.denied_time += 1
            return
        pcie = size if room_gpu >= size and ssd_us + size / self.rates[1] <= self.window_us else 0
        if not pcie and not ssd:
            self.denied_time += 1
            return
        self.proposals += 1
        self.issued[0] += ssd
        self.issued[1] += pcie
        self.pending = key, record["eval"], size, ssd, pcie

    def summary(self, baseline):
        result = {"proposals": self.proposals, "correct": self.correct, "denied_space": self.denied_space,
                  "denied_time": self.denied_time, "trained_sources": len(self.transitions)}
        for name, issued, covered, demand in zip(("ssd", "pcie"), self.issued, self.covered,
                                                (baseline.ssd_bytes, baseline.h2d_bytes)):
            result[name] = {"early_bytes": issued, "timely_demand_bytes": covered,
                            "wasted_bytes": issued - covered, "uncovered_demand_bytes": demand - covered,
                            "total_transfer_bytes": demand + issued - covered}
        return result


def replay(path, vram_mib, ram_mib, policies, allow_incomplete=False, overlap=None):
    simulations = [Replay(vram * 1024**2, ram_mib * 1024**2, policy)
                   for vram in vram_mib for policy in policies]
    predictors = []
    if overlap:
        training, window, ssd, pcie = overlap
        if Path(training).samefile(path):
            raise ValueError("Overlap training and evaluation require different traces")
        for value in (window, ssd, pcie):
            integer(value, "overlap window/rate", 1, 10**9)
        transitions = OverlapReplay.train(read_trace(training))
        predictors = [OverlapReplay(transitions, window, ssd, pcie) for _ in simulations]
    for record in read_trace(path, allow_incomplete):
        for index, simulation in enumerate(simulations):
            gpu, ram = simulation.route(record)
            if predictors:
                predictors[index].score(record, gpu, ram)
                predictors[index].predict(record, simulation)
    results = [simulation.summary() for simulation in simulations]
    for result, prediction, simulation in zip(results, predictors, simulations):
        result["lookahead"] = prediction.summary(simulation)
    report = {"version": 1, "partial_allowed": allow_incomplete,
            "scope": "unified_quantized_expert_bundles_inclusive_ram_gpu",
            "limitations": ["No estimate of tokens/s, disk latency, compute or synchronization.",
                            "Native per-layout banks and row tiles are not represented.",
                            "Repeated experts within one route are transferred once.",
                            "Trace evaluations are not necessarily generated tokens.",
                            "Results use an initially empty cache and the recorded shared-runner order."],
            "results": results}
    if overlap:
        report["overlap_assumptions"] = {"window_us": window, "ssd_mib_s": ssd, "pcie_mib_s": pcie,
            "scope": "held-out decode trace; empty caches, one bundle, spare slots, fixed measured rates, serial links",
            "limitations": "Optimistic timely-byte bound within the specified window. OS I/O jitter, dispatch overhead, "
                           "page alignment, native tile banks and in-flight slot fences are not modeled."}
    return report


def plan_placement(path, layers, host_layers, experts_per_layer, bank_bytes):
    """Estimate the cost of streaming each layer using equal-sized shadow caches."""
    integer(layers, "layer count", 2, 4096)
    integer(host_layers, "host layer count", 1, layers - 1)
    integer(experts_per_layer, "expert count", 1, 65536)
    integer(bank_bytes, "expert bank size", 1)
    sizes = {}
    caches = {}
    scores = Counter()
    model = previous_eval = None
    decode_evals = 0
    baseline = range(host_layers)
    slots = None
    for evaluation, records in groupby(read_trace(path), key=lambda row: row["eval"]):
        if previous_eval is not None and evaluation <= previous_eval:
            raise ValueError("Expected strictly increasing evaluation IDs from one runner")
        previous_eval = evaluation
        group = {}
        for record in records:
            if model is None:
                model = record["model"]
            layer = record["layer"]
            if record["model"] != model or layer >= layers or layer in group:
                raise ValueError("Expected one whole-expert route per layer of a single model")
            if max(record["experts"]) >= experts_per_layer:
                raise ValueError("Route exceeds the specified expert count")
            if sizes.setdefault(layer, record["bytes"]) != record["bytes"]:
                raise ValueError("Expert byte size changed within a layer")
            group[layer] = (record["tokens"], dict.fromkeys(record["experts"]))
        # A split prefill can omit the output layer when no logits are requested.
        # Only complete decode evaluations contribute to the ranking.
        decode = all(tokens == 1 for tokens, _ in group.values())
        if decode and len(group) != layers:
            raise ValueError("Capture must include every layer in each single-token decode evaluation")
        if slots is None:
            if any(layer not in sizes for layer in baseline):
                continue
            slots = min(experts_per_layer, bank_bytes // sum(sizes[layer] for layer in baseline))
            if not slots:
                raise ValueError("Expert bank is too small for one slot per host layer")
            caches = {layer: ExpertCache(slots, "slru") for layer in range(layers)}
        decode_evals += int(decode)
        for layer, (_, ids) in group.items():
            cache = caches[layer]
            if len(ids) > slots:
                if decode:
                    raise ValueError("Too few slots for the routed experts of one token")
                # Wide prefill allocations do not fit the per-layer shadow.
                continue
            # Mirror native promotion order and the sorted upload of misses.
            order = [expert for expert in ids if expert in cache]
            order.extend(sorted(expert for expert in ids if expert not in cache))
            misses = cache.access_batch(dict.fromkeys(order, 1), 1)
            if decode:
                scores[layer] += len(misses) * sizes[layer]

    if not decode_evals:
        raise ValueError("Trace contains no complete single-token decode evaluations")
    # Keep the original number of host layers in each bundle-size class so
    # moving a high-miss layer to VRAM does not increase resident weight bytes.
    quotas = Counter(sizes[layer] for layer in baseline)
    host = []
    for size, quota in quotas.items():
        candidates = (layer for layer in sizes if sizes[layer] == size)
        host.extend(sorted(candidates, key=lambda layer: (scores[layer], layer))[:quota])
    host.sort()
    resident = sorted(set(sizes).difference(host))
    pattern = "blk[.](" + "|".join(map(str, host)) + ")[.]ffn_(gate|up|down|gate_up)_exps[.]"
    return {"model": model, "decode_evaluations": decode_evals, "slots_per_layer": slots,
            "host_layers": host, "resident_layers": resident, "override_tensor": pattern + "=CPU",
            "baseline_shadow_miss_bytes": sum(scores[layer] for layer in baseline),
            "selected_shadow_miss_bytes": sum(scores[layer] for layer in host)}


def placement_main(argv):
    parser = argparse.ArgumentParser(description="Plan whole-expert offload from a complete all-layer trace.")
    parser.add_argument("trace", type=Path)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--host-layers", type=int, required=True)
    parser.add_argument("--experts-per-layer", type=int, required=True)
    parser.add_argument("--bank-mib", type=int, required=True, help="Usable GPU expert bank in MiB")
    args = parser.parse_args(argv)
    try:
        report = plan_placement(args.trace, args.layers, args.host_layers, args.experts_per_layer, args.bank_mib * 1024**2)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Placement planning failed: {error}\n")
    print(json.dumps(report, indent=2))


def learn_warm_profile(path, layers, experts_per_layer, warm_mib):
    """Rank individual experts for bounded startup warming from complete decode traces."""
    integer(layers, "layer count", 1, 4096)
    integer(experts_per_layer, "expert count", 1, 65536)
    integer(layers * experts_per_layer, "model expert count", 1, 262144)
    integer(warm_mib, "warmup MiB", 1, 1 << 20)
    model = None
    sizes = {}
    hits = Counter()
    for route in read_trace(path):
        if model is None:
            model = route["model"]
        layer = route["layer"]
        if route["model"] != model or layer >= layers or max(route["experts"]) >= experts_per_layer:
            raise ValueError("Expected one model with the specified layer and expert counts")
        if sizes.setdefault(layer, route["bytes"]) != route["bytes"]:
            raise ValueError("Expert byte size changed within a layer")
        if route["tokens"] == 1:
            hits.update((layer, expert) for expert in set(route["experts"]))
    if not hits:
        raise ValueError("Trace contains no single-token decode routes")
    budget = warm_mib * 1024**2
    candidates = (key for key in hits if sizes[key[0]] <= budget)
    ranked = sorted(candidates, key=lambda key: (-hits[key], key))[:4096]
    if not ranked:
        raise ValueError("Warmup budget is too small for one expert bundle")
    rows = [f"wildllama-expert-warm-v1 {layers} {experts_per_layer} {budget} {len(ranked)}"]
    rows.extend(f"{layer} {expert} {sizes[layer]}" for layer, expert in ranked)
    return "\n".join(rows) + "\n"


def warm_profile_main(argv):
    parser = argparse.ArgumentParser(description="Export a per-expert startup warmup profile from a complete trace.")
    parser.add_argument("trace", type=Path)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--experts-per-layer", type=int, required=True)
    parser.add_argument("--warm-mib", type=int, required=True, help="Upper bound for mapped host pages advised at startup")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        encoded = learn_warm_profile(args.trace, args.layers, args.experts_per_layer, args.warm_mib)
        with args.output.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(encoded)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Warm profile export failed: {error}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--vram-mib", type=int, nargs="+", default=[1024, 2048, 4096, 6144])
    parser.add_argument("--ram-mib", type=int, default=6144)
    parser.add_argument("--policies", nargs="+", choices=["lru", "slru", "admission"], default=["lru", "slru", "admission"])
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overlap-train", type=Path, help="Separate complete training trace from the same model")
    parser.add_argument("--window-us", type=int, help="Measured overlap window per layer in microseconds")
    parser.add_argument("--ssd-mib-s", type=int, help="Measured effective SSD throughput")
    parser.add_argument("--pcie-mib-s", type=int, help="Measured effective host-to-device throughput")
    args = parser.parse_args()
    if args.ram_mib < 0 or any(value < 0 for value in args.vram_mib):
        parser.error("Memory budgets must be nonnegative")
    if args.allow_incomplete:
        print("Warning: partial traces can bias cache estimates; no throughput inference is valid.", file=sys.stderr)
    try:
        overlap = (args.overlap_train, args.window_us, args.ssd_mib_s, args.pcie_mib_s)
        if any(value is not None for value in overlap) and any(value is None for value in overlap):
            parser.error("Overlap replay requires --overlap-train, --window-us, --ssd-mib-s and --pcie-mib-s together")
        report = replay(args.trace, args.vram_mib, args.ram_mib, args.policies, args.allow_incomplete,
                        overlap if args.overlap_train else None)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Trace replay failed: {error}\n")
    encoded = json.dumps(report, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(encoded + "\n")
    else:
        print(encoded)


if __name__ == "__main__":
    if sys.argv[1:2] == ["placement"]:
        placement_main(sys.argv[2:])
    elif sys.argv[1:2] == ["warm-profile"]:
        warm_profile_main(sys.argv[2:])
    else:
        main()
