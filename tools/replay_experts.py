"""Replay layer-ordered expert requests against a byte-budgeted LRU and serial link."""
import argparse
from collections import OrderedDict, deque
import json
import math


def replay(events, policy, budget, expert_bytes, bandwidth, gap, latency, predictions=None):
    size = expert_bytes.__getitem__ if isinstance(expert_bytes, dict) else lambda _: expert_bytes
    if (isinstance(expert_bytes, dict) and (not expert_bytes or min(expert_bytes.values()) <= 0
                                          or max(expert_bytes.values()) > budget)) or (
            not isinstance(expert_bytes, dict) and not 0 < expert_bytes <= budget):
        raise ValueError('Every expert must fit in the cache budget')
    cache, pending = OrderedDict(), deque()
    used = now = stall = loaded = wasted = hits = requests = 0
    last_experts = {}

    def complete(until):
        nonlocal used, wasted
        while pending and pending[0][0] <= until:
            _, key, speculative = pending.popleft()
            while used + size(key) > budget:
                evicted, untouched = cache.popitem(last=False)
                wasted += size(evicted) * untouched
                used -= size(evicted)
            cache[key] = speculative
            used += size(key)

    def submit(key, speculative):
        nonlocal loaded
        start = max(now, pending[-1][0]) if pending else now
        finish = start + latency + size(key) / bandwidth
        pending.append((finish, key, speculative))
        loaded += size(key)
        return finish

    for i, event in enumerate(events):
        now += gap if i else 0
        complete(now)
        layer = event['layer']
        for expert in sorted(event['experts']):
            requests += 1
            key = (layer, expert)
            if key in cache:
                hits += 1
            else:
                finish = next((end for end, k, _ in pending if k == key), None)
                if finish is None:
                    finish = submit(key, False)
                stall += finish - now
                now = finish
                complete(now)
            cache[key] = False
            cache.move_to_end(key)
        last_experts[layer] = event['experts']
        if i + 1 < len(events) and policy != 'none':
            nxt = events[i + 1]
            guesses = (predictions[i + 1] if policy == 'predictor' else
                       last_experts.get(nxt['layer'], ()) if policy == 'previous' else nxt['experts'])
            for expert in sorted(guesses):
                key = (nxt['layer'], expert)
                if key not in cache and not any(k == key for _, k, _ in pending):
                    submit(key, True)
    wasted += sum(size(k) for k, unused in cache.items() if unused)
    wasted += sum(size(k) for _, k, unused in pending if unused)
    return dict(requests=requests, ready_hits=hits, bytes_scheduled=loaded,
                unused_prefetch_bytes_scheduled=wasted, transfer_stall_us=stall * 1e6,
                modeled_elapsed_us=now * 1e6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', help='JSONL with token, layer, experts; one row per routed layer per token')
    parser.add_argument('--cache-bytes', required=True, type=int)
    parser.add_argument('--expert-bytes', required=True, type=int, help='Total bytes per expert slot across its projections')
    parser.add_argument('--link-gbps', required=True, type=float, help='Effective decimal GB/s, not gigabits')
    parser.add_argument('--gap-us', required=True, type=float, help='Assumed compute gap between layer requests')
    parser.add_argument('--latency-us', default=0., type=float, help='Fixed overhead per transfer')
    args = parser.parse_args()
    numbers = (args.link_gbps, args.gap_us, args.latency_us)
    if not all(map(math.isfinite, numbers)) or min(numbers) < 0 or args.link_gbps == 0 or not 0 < args.expert_bytes <= args.cache_bytes:
        parser.error('Require finite nonnegative timings, positive bandwidth, and cache capacity for at least one expert')
    try:
        with open(args.trace) as f:
            events = [json.loads(line) for line in f if line.strip()]
        if not events:
            raise ValueError('empty trace')
        last = (-1, -1)
        for row in events:
            key = (row['token'], row['layer'])
            experts = row['experts']
            if (not all(type(n) is int and n >= 0 for n in key) or key <= last
                    or not isinstance(experts, list) or not experts
                    or not all(type(n) is int and n >= 0 for n in experts)
                    or len(set(experts)) != len(experts)):
                raise ValueError(f'invalid or out-of-order event: {row}')
            last = key
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({p: replay(events, p, args.cache_bytes, args.expert_bytes,
                                args.link_gbps * 1e9, args.gap_us * 1e-6, args.latency_us * 1e-6)
                      for p in ('none', 'previous', 'oracle')}, indent=2))


if __name__ == '__main__':
    main()
