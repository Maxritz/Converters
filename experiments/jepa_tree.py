"""Offline set-valued JEPA-style span drafting with a matched token-tree baseline."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import gguf
import numpy as np

from experiments.jepa_draft import collect


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def budget_tree(paths, budget):
    nodes = set()
    for path in paths:
        for k in range(1, len(path) + 1):
            prefix = tuple(path[:k])
            if prefix not in nodes and len(nodes) == budget:
                break
            nodes.add(prefix)
    return nodes


def matched(nodes, target):
    return max((k for k in range(1, len(target) + 1) if tuple(target[:k]) in nodes), default=0)


def span_clusters(features, weights, branches):
    flat = normalize(features)
    centers = [flat[np.argmax(weights)]]
    while len(centers) < min(branches, len(flat)):
        remaining = 1 - (flat @ np.asarray(centers).T).max(axis=1)
        idx = np.argmax(weights * remaining)
        if remaining[idx] <= 1e-6:
            break
        centers.append(flat[idx])
    return flat, (flat @ np.asarray(centers).T).argmax(axis=1)


def raaga_paths(keys, spans, paths, weights, branches, mode):
    """Rank observed phrases by predicted span modes, without decoding centroids."""
    states = normalize(spans)
    semantic = normalize(states.mean(axis=1))
    trajectory = np.concatenate((keys[:, None, :], states), axis=1)
    motion = normalize(np.diff(trajectory, axis=1).reshape(len(keys), -1))
    features = {'semantic': semantic, 'motion': motion,
                'blend': np.concatenate((semantic, motion), axis=1)}[mode]
    vectors, labels = span_clusters(features, weights, branches)
    representatives = []
    for c in np.unique(labels):
        mask = labels == c
        centroid = normalize(np.average(vectors[mask], axis=0, weights=weights[mask]))
        # Choose a real phrase near the mode, favoring close prefix matches.
        affinity = np.clip(vectors[mask] @ centroid, -1, 1)
        rank = weights[mask] * np.exp(affinity)
        path = tuple(paths[mask][np.argmax(rank)])
        representatives.append((weights[mask].sum(), path))
    return list(dict.fromkeys(path for _, path in sorted(representatives, reverse=True)))


def blend_votes(votes, representatives, bonus):
    """Boost motion representatives without overturning strong token consensus."""
    preferred = set(representatives)
    return sorted(votes, key=lambda path: (-votes[path] * (1 + bonus * (path in preferred)), path))


def latent_paths(spans, weights, branches, readout):
    """Predict a set by locally clustering frozen future-span representations."""
    _, labels = span_clusters(spans.reshape(len(spans), -1), weights, branches)
    paths = []
    for c in np.unique(labels):
        mask = labels == c
        if mask.any():
            centroid = np.average(spans[mask], axis=0, weights=weights[mask])
            paths.append((weights[mask].sum(), tuple((centroid @ readout).argmax(axis=1))))
    return [path for _, path in sorted(paths, reverse=True)]


def windows(sequences, depth):
    keys, spans, paths, first = [], [], [], []
    for h, ids in sequences:
        for i in range(len(h) - depth):
            keys.append(h[i])
            spans.append(h[i+1:i+depth+1])
            paths.append(ids[i+1:i+depth+1])
            first.append(ids[i])
    return normalize(np.asarray(keys)), np.asarray(spans), np.asarray(paths), np.asarray(first)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tracer')
    p.add_argument('model')
    p.add_argument('prompts', type=Path)
    p.add_argument('--steps', type=int, default=24)
    p.add_argument('--rollouts', type=int, default=3)
    p.add_argument('--depth', type=int, default=2, help='Draft depth beyond the known first token')
    p.add_argument('--nodes', type=int, default=4)
    p.add_argument('--neighbors', type=int, default=24)
    p.add_argument('--motion-bonus', type=float, default=0.25)
    args = p.parse_args()
    if not np.isfinite(args.motion_bonus) or args.motion_bonus < 0:
        p.error('Motion bonus must be finite and nonnegative')
    if min(args.depth, args.nodes, args.neighbors) < 1 or args.steps < args.depth or args.rollouts < 2:
        p.error('Require positive depth, nodes and neighbors, steps >= depth and at least two rollouts')
    prompts = json.loads(args.prompts.read_text())
    if not prompts['train'] or not prompts['test'] or set(prompts['train']) & set(prompts['test']):
        p.error('Need nonempty disjoint prompt lists')
    r = gguf.GGUFReader(args.model)
    if r.fields['general.architecture'].contents() != 'llama':
        p.error('Only the Llama readout is supported')
    tensors = {t.name: t for t in r.tensors}
    out = tensors.get('output.weight', tensors.get('token_embd.weight'))
    readout = gguf.quants.dequantize(out.data, out.tensor_type).astype('float32').T
    train = []
    for seed in range(args.rollouts):
        train.extend(collect(args.tracer, args.model, prompts['train'], args.steps, seed=seed))
    test = collect(args.tracer, args.model, prompts['test'], args.steps)
    keys, spans, paths, first = windows(train, args.depth)
    queries, _, truth, known = windows(test, args.depth)
    if not len(keys) or not len(queries):
        p.error('No windows at this depth')
    stats = {name: dict(accepted=0, nodes=0, multi_branch_windows=0, covered_windows=0)
             for name in ('token_tree', 'latent_tree', 'raaga_semantic', 'raaga_motion', 'raaga_blend', 'token_motion_blend')}
    for query, target, token in zip(queries, truth, known):
        sims = keys @ query
        # Both methods condition on the same hidden state and known first token.
        candidates = np.flatnonzero(first == token)
        idx = candidates[np.argsort(-sims[candidates], kind='stable')[:args.neighbors]]
        if not len(idx):
            continue
        w = np.exp(8 * (sims[idx] - sims[idx].max()))
        votes = defaultdict(float)
        for path, weight in zip(paths[idx], w):
            votes[tuple(path)] += weight
        token_paths = sorted(votes, key=lambda path: (-votes[path], path))
        latent = latent_paths(spans[idx], w, args.nodes, readout)
        ranked = {'token_tree': token_paths, 'latent_tree': latent}
        for mode in ('semantic', 'motion', 'blend'):
            representatives = raaga_paths(keys[idx], spans[idx], paths[idx], w, args.nodes, mode)
            ranked['raaga_' + mode] = list(dict.fromkeys(representatives + token_paths))
            if mode == 'motion':
                ranked['token_motion_blend'] = blend_votes(votes, representatives, args.motion_bonus)
        for name, guesses in ranked.items():
            nodes = budget_tree(guesses, args.nodes)
            s = stats[name]
            s['accepted'] += matched(nodes, target)
            s['nodes'] += len(nodes)
            s['multi_branch_windows'] += len({node[0] for node in nodes}) > 1
            s['covered_windows'] += 1
    print(json.dumps({'windows': len(queries), 'training_windows': len(keys), 'node_cap': args.nodes, 'motion_bonus': args.motion_bonus,
                      **{name: {**s, 'extra_tokens_per_window': s['accepted'] / len(queries)}
                         for name, s in stats.items()}}, indent=2))


if __name__ == '__main__':
    main()
