"""Score speculative expert prefetch on disjoint Qwen traces; never change routes."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('traces', type=Path)
    a = p.parse_args()
    freq, adjacent = defaultdict(Counter), defaultdict(Counter)
    for path in sorted(a.traces.glob('train-*.jsonl')):
        prev = None
        for row in load(path):
            layer = row['layer']
            freq[layer].update(row['experts'])
            if prev and prev['token'] == row['token'] and prev['layer'] == layer-1:
                for e in prev['experts']:
                    adjacent[layer, e].update(row['experts'])
            prev = row
    if not freq:
        raise ValueError('missing training rows')
    for path in sorted(a.traces.glob('test-*.jsonl')):
        scores = Counter()
        prev = None
        last = {}
        for row in load(path):
            layer, truth = row['layer'], set(row['experts'])
            prior = freq[layer]
            if layer in last:
                source = prev['experts'] if prev and prev['token'] == row['token'] and prev['layer'] == layer-1 else []
                def conditional(e):
                    return sum(adjacent[layer, v][e] / max(1, freq[layer-1][v]) for v in source)
                for budget in (4, 8, 16):
                    variants = {
                        'popularity': sorted(prior, key=lambda e: (-prior[e], e)),
                        'previous_token': last[layer],
                        'cross_layer': sorted(prior, key=lambda e: (-conditional(e), -prior[e], e)),
                        'combined': sorted(prior, key=lambda e: (-(conditional(e)/max(1,len(source)) + (e in last[layer])), -prior[e], e)),
                    }
                    for name, order in variants.items():
                        picks = order[:budget]
                        scores[name, budget, 'requested'] += len(picks)
                        scores[name, budget, 'hit'] += len(truth.intersection(picks))
                        scores[name, budget, 'active'] += len(truth)
            last[layer], prev = row['experts'], row
        for name, budget in sorted({(name, budget) for name, budget, _ in scores}):
            print(json.dumps(dict(trace=path.name, rule=name, budget=budget, **{
                k: scores[name, budget, k] for k in ('requested', 'hit', 'active')})))


if __name__ == '__main__':
    main()
