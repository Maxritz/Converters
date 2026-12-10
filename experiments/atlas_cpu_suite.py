"""Run held-out routing prediction and equal-budget replay on a sparse CPU fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess

from experiments.atlas_router import ARMS, benchmark, discover_period, examples, predictor
from tools.replay_experts import replay

# Whole families held out, not neighboring tokens of training runs.
PROMPTS = {
    'train': ['A fox follows a winding path.', 'Rain falls on a quiet lake.',
              'The small bird returns to its tree.', 'The wind pushes a boat to shore.',
              'A rabbit hides under a bush.', 'Snow covers the empty road.'],
    'test': ['Compute 123 plus 87 and show your work.', 'Convert three hours into minutes.',
             'def square(x): return x * x', 'SELECT id FROM items ORDER BY id;'],
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tracer')
    p.add_argument('model', type=Path)
    p.add_argument('traces', type=Path)
    p.add_argument('--gguf-sizes', action='store_true', help='Read expert sizes from routed tensors, not the compact fixture constant')
    p.add_argument('--slots', type=int, nargs='+', default=[2, 4, 8])
    p.add_argument('--steps', type=int, default=48)
    args = p.parse_args()
    if min(args.slots) <= 0 or args.steps <= 0:
        p.error('Slots and steps must be positive')
    args.traces.mkdir(parents=True, exist_ok=True)
    splits = {}
    for split, prompts in PROMPTS.items():
        splits[split] = []
        for i, prompt in enumerate(prompts):
            call = subprocess.run([args.tracer, str(args.model), prompt, str(args.steps)],
                                  capture_output=True, text=True, timeout=120)
            if call.returncode:
                raise RuntimeError(call.stderr[-4000:])
            (args.traces / f'{split}-{i}.jsonl').write_text(call.stdout)
            splits[split].append([json.loads(line) for line in call.stdout.splitlines()])
    train, test = splits['train'], splits['test']
    if len({tuple(sorted(r['experts'])) for run in test for r in run}) <= 1:
        p.error('Degenerate test routing; need differing expert sets')
    period, cv = discover_period(train)
    scores = benchmark(train, test, period=period)
    previous_counts = []
    for run in test:
        correct = 0
        for features, actual in examples(run, period=period):
            correct += features['recent'][1] == actual
        previous_counts.append((correct, len(run)))
    hits, events = map(sum, zip(*previous_counts))
    scores['previous'] = dict(exact_set_accuracy=hits / events, correct=hits, events=events,
                              run_scores=[hits / n for hits, n in previous_counts])
    # Negative control: break conditional history while retaining layer-wise frequencies.
    rng = random.Random(42)
    shuffled = []
    for run in train:
        pools = {l: [r['experts'] for r in run if r['layer'] == l] for l in {r['layer'] for r in run}}
        for pool in pools.values():
            rng.shuffle(pool)
        shuffled.append([{**r, 'experts': pools[r['layer']].pop()} for r in run])
    controls = {'shuffled_generic': benchmark(shuffled, test, period=period)['generic']}
    if period:
        controls['phase_shifted'] = benchmark(train, test, period=period, phase_offset=1)
    # Slots are 3 projections * 256 * 512 * 2 bytes in the compact F16 fixture.
    expert_bytes = 786432
    if args.gguf_sizes:
        from experiments.stream_disk import offsets
        expert_bytes = {k: sum(n for _, n in parts) for k, parts in offsets(args.model).items()}
        if not expert_bytes or any((r['layer'], e) not in expert_bytes for run in train + test
                                   for r in run for e in r['experts']):
            p.error('Trace does not match recognized routed expert tensors')
    slot = max(expert_bytes.values()) if isinstance(expert_bytes, dict) else expert_bytes
    overlap = {}
    for policy in ('previous', *ARMS):
        pred = predictor(train, ARMS[policy], period) if policy in ARMS else None
        matches = requested = guessed = 0
        for run in test:
            for x, y in examples(run, period=period):
                picks = pred(x) if pred else (x['recent'][1] or ())
                matches += len(set(picks).intersection(y))
                requested += len(y)
                guessed += len(picks)
        overlap[policy] = dict(recall=matches / requested, precision=matches / guessed if guessed else 0)
    replay_result = {}
    for slots in args.slots:
        totals = {}
        for policy in ('none', 'previous', 'oracle', *ARMS):
            pred = predictor(train, ARMS[policy], period) if policy in ARMS else None
            totals[policy] = []
            for run in test:
                picks = [pred(x) for x, _ in examples(run, period=period)] if pred else None
                totals[policy].append(replay(run, 'predictor' if pred else policy, slots * slot,
                                            expert_bytes, 12e9, 100e-6, 0, predictions=picks))
        replay_result[slots] = totals
    with args.model.open('rb') as model:
        checksum = hashlib.file_digest(model, 'sha256').hexdigest()
    print(json.dumps(dict(model_sha256=checksum, slot_bytes=slot, overlap=overlap,
                          phase_period=period, phase_train_cv=cv, scores=scores,
                          controls=controls, modeled_replay=replay_result), indent=2))


if __name__ == '__main__':
    main()
