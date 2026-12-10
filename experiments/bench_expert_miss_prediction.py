"""Causal next-layer expert prediction and equal-budget cache replay."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np

E = 32


def load(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def features(rows):
    last = {}
    ema = {}
    prev = None
    zero = np.zeros(E)
    for row in rows:
        layer, token, experts = row['layer'], row['token'], row['experts']
        cross = prev[2] if prev and prev[:2] == (token, layer-1) else zero
        previous = last.get(layer, zero)
        smooth = ema.get(layer, zero)
        target = np.zeros(E)
        target[experts] = 1
        yield layer, experts, cross, previous, smooth, target
        last[layer] = target
        ema[layer] = 0.75*smooth + 0.25*target
        prev = token, layer, target


def fit(paths):
    data = {}
    for p in paths:
        for layer, _, cross, previous, smooth, target in features(load(p)):
            data.setdefault(layer, []).append((np.r_[1, cross, previous, smooth], target))
    heads = {}
    for layer, rows in data.items():
        x, y = map(np.stack, zip(*rows))
        reg = np.eye(x.shape[1])*16
        reg[0, 0] = 0
        heads[layer] = (np.linalg.solve(x.T@x + reg, x.T@y), y.mean(axis=0))
    return heads


def replay(rows, heads, capacity, budget):
    rules = ('none', 'popularity', 'previous', 'ema', 'ridge_cross_token', 'ridge_ge_05', 'ridge_ge_065', 'oracle')
    cache = {}
    counts = {r: dict(prefetched=0, useful=0, misses=0, exposed=0, layers=0, layers_with_exposed=0) for r in rules}
    for layer, experts, cross, previous, smooth, target in features(rows):
        lru = cache.setdefault(layer, OrderedDict())
        cold = set(range(E))-lru.keys()
        true = set(experts)
        misses = cold & true
        w, popular = heads[layer]
        score = {'popularity': popular, 'previous': previous + 0.01*popular,
                 'ema': smooth + 0.01*popular, 'ridge_cross_token': np.r_[1,cross,previous,smooth]@w,
                 'oracle': target}
        score['ridge_ge_05'] = score['ridge_ge_065'] = score['ridge_cross_token']
        for name in rules:
            if name == 'none':
                pick = []
            else:
                pick = sorted(cold, key=lambda e: (-score[name][e], e))[:budget]
                if name in ('ridge_ge_05', 'ridge_ge_065'):
                    threshold = 0.5 if name == 'ridge_ge_05' else 0.65
                    pick = [e for e in pick if score[name][e] >= threshold]
                if name == 'oracle':
                    pick = [e for e in pick if e in true]
            hit = len(misses.intersection(pick))
            exposed = len(misses)-hit
            c = counts[name]
            c['prefetched'] += len(pick)
            c['useful'] += hit
            c['misses'] += len(misses)
            c['exposed'] += exposed
            c['layers'] += 1
            c['layers_with_exposed'] += bool(exposed)
        # Only demand admits an expert; speculative staging never evicts.
        for e in experts:
            lru[e] = None
            lru.move_to_end(e)
            if len(lru) > capacity:
                lru.popitem(last=False)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace_dir', type=Path)
    a = p.parse_args()
    heads = fit(sorted(a.trace_dir.glob('train-*.jsonl')))
    for path in sorted(a.trace_dir.glob('test-*.jsonl')):
        rows = load(path)
        for capacity in (16, 20, 24, 28):
            for budget in (1, 2, 4):
                for rule, stats in replay(rows, heads, capacity, budget).items():
                    print(json.dumps(dict(trace=path.name, capacity=capacity, budget=budget, rule=rule, **stats)))


if __name__ == '__main__':
    main()
