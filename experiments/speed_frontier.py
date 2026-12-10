"""Optimistic speed ceilings from raw paired traces, not GPU measurements."""
import argparse
import json
import statistics
from collections import defaultdict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('logs')
    p.add_argument('--target', type=float, default=300)
    a = p.parse_args()
    if a.target <= 1:
        p.error('target must exceed 1')
    groups = defaultdict(list)
    with open(a.logs) as logs:
        for line in logs:
            row = json.loads(line)
            if row['arm'] == 'trie' and row['parity']:
                groups[row['case']].append(row)
    for case, rows in groups.items():
        def median(f):
            return round(statistics.median(map(f, rows)), 5)
        print(json.dumps(dict(case=case, pairs=len(rows),
            budget_ms=median(lambda r: (r['base_ms'] + r['base_prefill_ms']) / a.target),
            prefill_ms=median(lambda r: r['base_prefill_ms']),
            free_decode_ceiling=median(lambda r: 1 + r['base_ms'] / r['base_prefill_ms']),
            actual_speedup=median(lambda r: (r['base_ms'] + r['base_prefill_ms']) / (r['spec_ms'] + r['spec_prefill_ms'])),
            decode_call_reduction=median(lambda r: r['base_calls'] / (r['spec_calls'] + r['replay_calls'])),
            checkpoint_mb=median(lambda r: r['checkpoint_bytes'] / 1e6))))


if __name__ == '__main__':
    main()
