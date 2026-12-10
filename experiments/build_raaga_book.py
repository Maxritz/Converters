"""Compile motion-selected observed phrases from frozen-target JEPA traces."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from experiments.jepa_draft import collect
from experiments.jepa_tree import normalize, raaga_paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tracer')
    p.add_argument('model')
    p.add_argument('prompts', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--rollouts', type=int, default=3)
    args = p.parse_args()
    if args.steps < 5 or args.rollouts < 2:
        p.error('Need at least 5 steps and 2 rollouts')
    data = json.loads(args.prompts.read_text())
    if not data['train'] or set(data['train']) & set(data['test']):
        p.error('Require nonempty, disjoint training prompts')
    groups = defaultdict(list)
    depth = 3
    for seed in range(args.rollouts):
        for states, tokens in collect(args.tracer, args.model, data['train'], args.steps, seed=seed):
            for i in range(1, len(tokens) - depth):
                for width in range(2, min(i + 1, 4) + 1):
                    key = tuple(tokens[i-width+1:i+1])
                    groups[key].append((states[i], states[i+1:i+depth+1], tokens[i+1:i+depth+1]))
    entries = 0
    with args.output.open('x') as output:
        for key, rows in sorted(groups.items()):
            if len(rows) < 2:
                continue
            keys, spans, paths = map(np.asarray, zip(*rows))
            choices = raaga_paths(normalize(keys), spans, paths, np.ones(len(rows)), 2, 'motion')
            for path in choices:
                print(len(key), *key, len(path), *path, file=output)
                entries += 1
    print(f'{entries} motion-selected entries')


if __name__ == '__main__':
    main()
