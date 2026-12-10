"""Causal Atlas routing pilot: separate symbolic feature arms and whole-run splits."""
import argparse
from collections import Counter, defaultdict, deque
import json
import random


ARMS = {
    'topology': ('layer',), 'generic': ('layer', 'recent'), 'flat_phase': ('layer', 'phase'),
    'C_RAGA': ('layer', 'direction'), 'H_RAGA': ('layer', 'motif'),
    'C_TALA': ('layer', 'hierarchy'), 'H_TALA': ('layer', 'anchor'),
    'C_FULL': ('layer', 'direction', 'hierarchy'),
    'H_FULL': ('layer', 'motif', 'anchor'),
    'CROSS': ('layer', 'direction', 'anchor'),
    'CROSS2': ('layer', 'motif', 'hierarchy'),
}


def examples(run, *, phase_offset=0, period=12):
    previous = deque(maxlen=3)
    last_at_layer = {}
    for row in run:
        token, layer = row['token'], row['layer']  # known execution schedule
        recent = tuple(previous)
        phase = (token + phase_offset) % period if period else 0
        prior = recent[-1] if recent else (-1, ())
        features = dict(layer=layer, phase=phase, recent=(prior, last_at_layer.get(layer)),
                        direction=tuple((layer - old_layer, route) for old_layer, route in recent[-2:]),
                        motif=tuple(route for _, route in recent),
                        hierarchy=(phase // 3, phase % 3),
                        anchor=(phase // 4, phase in (0, 4, 8)))
        target = tuple(sorted(row['experts']))
        yield features, target
        previous.append((layer, target))
        last_at_layer[layer] = target


def predictor(train, columns, period):
    table = defaultdict(Counter)
    fallback = defaultdict(Counter)
    global_counts = Counter()
    for run in train:
        for x, y in examples(run, period=period):
            table[tuple(x[col] for col in columns)][y] += 1
            fallback[x['layer']][y] += 1
            global_counts[y] += 1

    def predict(x):
        counts = table.get(tuple(x[col] for col in columns)) or fallback.get(x['layer']) or global_counts
        return min(counts, key=lambda label: (-counts[label], label))

    return predict


def benchmark(train, test, *, phase_offset=0, period=12):
    if not train or not test or not all(train + test):
        raise ValueError('Need nonempty whole runs for both splits')
    results = {}
    for name, columns in ARMS.items():
        predict = predictor(train, columns, period)
        hits = total = 0
        run_scores = []
        for run in test:
            correct = count = 0
            for x, y in examples(run, phase_offset=phase_offset, period=period):
                correct += predict(x) == y
                count += 1
            hits += correct
            total += count
            run_scores.append(correct / count)
        results[name] = dict(exact_set_accuracy=hits / total, correct=hits, events=total, run_scores=run_scores)
    return results


def discover_period(train):
    """Leave-one-training-run-out period selection; abstain below a fixed margin."""
    if len(train) < 3:
        raise ValueError('Period discovery needs at least three training runs')
    scores = {}
    for period in (0, *range(2, 17)):
        folds = []
        for i, run in enumerate(train):
            predict = predictor(train[:i] + train[i+1:], ARMS['flat_phase'], period)
            folds.append(sum(predict(x) == y for x, y in examples(run, period=period)) / len(run))
        scores[period] = sum(folds) / len(folds)
    best = max(scores, key=scores.get)
    return (best if scores[best] - scores[0] >= .02 else 0), scores


def synthetic(seed, periodic):
    rng = random.Random(seed)
    return [dict(token=t, layer=l, experts=[((t % 12) // 3 + l) % 4 if periodic else rng.randrange(4)])
            for t in range(48) for l in range(3)]


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train', nargs='+')
    p.add_argument('--test', nargs='+')
    args = p.parse_args()
    if bool(args.train) != bool(args.test):
        p.error('Supply both splits or neither for synthetic controls')
    if args.train:
        train, test = list(map(load, args.train)), list(map(load, args.test))
        if any(a == b for a in train for b in test):
            p.error('Identical train/test runs')
        print(json.dumps(benchmark(train, test), indent=2))
        return
    scores = {}
    for label, periodic in [('periodic', True), ('iid', False)]:
        train = [synthetic(i, periodic) for i in range(4)]
        test = [synthetic(i, periodic) for i in range(4, 8)]
        scores[label] = benchmark(train, test)
        if periodic:
            scores['phase_shift_control'] = benchmark(train, test, phase_offset=1)
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
