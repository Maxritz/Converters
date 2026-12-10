"""Event-atomic demand-cache replay: score the whole route before admission."""
import argparse
from collections import Counter, defaultdict, deque, OrderedDict
import json
import math
from pathlib import Path

from experiments.bench_expert_prefetch_rules import load


def replay(events, cap, prior, rule):
    cache = set()
    freq, last = Counter(), {}
    future = defaultdict(deque)
    for t, event in enumerate(events):
        for e in event:
            future[e].append(t)
    hits = total = 0
    for t, event in enumerate(events):
        event = set(event)
        hits += len(event & cache)
        total += len(event)
        for e in event:
            future[e].popleft()
            freq[e] += 1
            last[e] = t
        if rule == 'static':
            # Static pins warm on first demand; no free initial loads.
            allowed = set(sorted(prior, key=lambda e: (-prior[e], e))[:cap])
            cache.update(event & allowed)
            continue
        pool = cache | event
        rank = {
            'lru': lambda e: (-last[e], e),
            'lfu': lambda e: (-freq[e], -last[e], e),
            'decay': lambda e: (-freq[e] * math.exp(-(t-last[e])/8), -last[e], e),
            'offline_next': lambda e: (future[e][0] if future[e] else math.inf, e),
        }[rule]
        cache = set(sorted(pool, key=rank)[:cap])
    return hits, total



def sequential_lru(events, cap):
    cache = OrderedDict()
    hits = total = 0
    for event in events:
        for e in event:
            hits += e in cache
            total += 1
            cache[e] = None
            cache.move_to_end(e)
            if len(cache) > cap:
                cache.popitem(last=False)
    return hits, total

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace_dir', type=Path)
    a = p.parse_args()
    prior = defaultdict(Counter)
    for path in sorted(a.trace_dir.glob('train-*.jsonl')):
        for row in load(path):
            prior[row['layer']].update(row['experts'])
    for path in sorted(a.trace_dir.glob('test-*.jsonl')):
        layers = defaultdict(list)
        for row in load(path):
            layers[row['layer']].append(row['experts'])
        for cap in (8, 12, 16, 20, 24, 28):
            for rule in ('lru', 'lfu', 'decay', 'static', 'offline_next'):
                pairs = [replay(events, cap, prior[layer], rule) for layer, events in layers.items()]
                reversed_pairs = [replay([e[::-1] for e in events], cap, prior[layer], rule)
                                  for layer, events in layers.items()]
                if pairs != reversed_pairs:
                    raise RuntimeError('within-event order affected replay')
                hits, total = map(sum, zip(*pairs))
                print(json.dumps(dict(trace=path.name, capacity=cap, policy=rule, hits=hits, total=total)))
            for order in ('recorded', 'reversed'):
                pairs = [sequential_lru(events if order == 'recorded' else [e[::-1] for e in events], cap)
                         for events in layers.values()]
                hits, total = map(sum, zip(*pairs))
                print(json.dumps(dict(trace=path.name, capacity=cap, policy='sequential_'+order, hits=hits, total=total)))


if __name__ == '__main__':
    main()
