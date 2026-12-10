"""Audit existing paired draft logs without treating repeated runs as new prompts."""
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent
CASES = {
    'qwen3moe-trie': 'spec-qwen3moe-trie-cpu.jsonl',
    'qwen3moe-serial-prose': 'spec-qwen3moe-serial-prose.jsonl',
    'qwen3moe-checkpoint-prose': 'spec-qwen3moe-checkpoint-prose.jsonl',
    'bonsai-trie': 'spec-bonsai-trie-cpu.jsonl',
    'qwen35-suffix': 'spec-qwen35-cpu.jsonl',
    'rot4-raga-tala': 'rot4-raga-tala-cpu.jsonl',
}


def audit():
    for label, file in CASES.items():
        groups = {}
        for row in map(json.loads, (ROOT / file).read_text().splitlines()):
            if label == 'rot4-raga-tala' and row['mode'] != 'raga_tala':
                continue
            case = row.get('prompt', row.get('case', 'prose'))
            groups.setdefault(case, []).extend(row.get('trials', [row]))
        for case, trials in groups.items():
            proposed = sum(t['proposed'] for t in trials)
            accepted = sum(t['accepted'] for t in trials)
            yield dict(arm=label, case=case, pairs=len(trials), exact=sum(t['parity'] for t in trials),
                       speedup=round(statistics.median(t['base_ms']/t['spec_ms'] for t in trials), 4),
                       accepted=accepted, proposed=proposed,
                       eos_runs=sum(t['eos'] for t in trials),
                       rollbacks=sum(t['rollbacks'] for t in trials))


if __name__ == '__main__':
    rows = list(audit())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
