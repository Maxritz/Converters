"""Real file reads under trace replay; synthetic payloads and compute gaps."""
import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import os
from pathlib import Path
import tempfile
from time import perf_counter, sleep

import numpy as np

from experiments.bench_expert_miss_prediction import E, features, fit, load


def replay(path, rows, heads, capacity, staging, mode, gap, size):
    direct = mode != 'os_buffered'
    fd = os.open(path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
    # Same total userspace arena size. Demand-only uses all slots for residency.
    resident_limit = capacity + staging if mode in ('arena_demand', 'os_buffered') else capacity
    local = {}
    pending = {}
    free = [mmap.mmap(-1, size) for _ in range((capacity+staging)*len(heads))]
    buffers = tuple(free)
    stats = dict(reads=0, staged=0, on_time=0, late=0, unused=0, cancelled=0,
                 hits=0, peak_owned_slots=0, stall_s=0., predictor_s=0., checksum=0)

    def read(key, slot):
        layer, expert = key
        offset = (layer*E+expert)*size
        if os.preadv(fd, [slot], offset) != size:
            raise OSError('short expert read')

    def acquire(cache):
        if len(cache) >= resident_limit:
            _, slot = cache.popitem(last=False)
            return slot
        return free.pop()

    def consume(key, slot):
        if slot[:8] != (key[0]*E+key[1]).to_bytes(8, 'little'):
            raise RuntimeError(f'wrong buffer for {key}')
        stats['checksum'] += int.from_bytes(slot[:8], 'little')

    started = perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            stream = iter(features(rows))
            current = next(stream, None)
            while current is not None:
                layer, experts, _, _, _, _ = current
                resident = local.setdefault(layer, OrderedDict())
                # At the simulated attention/compute deadline, cancel unused
                # queued reads. A running OS read cannot be preempted.
                demand_start = perf_counter()
                actual = set(experts)
                ready = {e for e, (_, f) in pending.items() if f.done()}
                if pending:
                    for e, (slot, f) in pending.items():
                        if e not in actual and f.cancel():
                            stats['cancelled'] += 1
                            free.append(slot)
                    for e, (slot, f) in pending.items():
                        if not f.cancelled() and e not in actual:
                            f.result()
                            stats['unused'] += 1
                            free.append(slot)
                for e in experts:
                    key = layer, e
                    if e in resident:
                        stats['hits'] += 1
                        slot = resident[e]
                    elif e in pending:
                        slot, f = pending[e]
                        f.result()
                        stats['on_time' if e in ready else 'late'] += 1
                        if len(resident) >= resident_limit:
                            free.append(resident.popitem(last=False)[1])
                        resident[e] = slot  # promote the same buffer, no copy
                    else:
                        slot = acquire(resident)
                        read(key, slot)
                        stats['reads'] += 1
                        resident[e] = slot
                    resident.move_to_end(e)
                    consume(key, slot)
                stats['stall_s'] += perf_counter()-demand_start
                pending = {}
                current = next(stream, None)
                if current is not None and mode not in ('arena_demand', 'arena_reserved', 'os_buffered'):
                    start = perf_counter()
                    nl, _, cross, previous, smooth, target = current
                    resident_next = local.get(nl, {})
                    w, popular = heads[nl]
                    if mode == 'ema':
                        scores = smooth + .01*popular
                    elif mode == 'oracle':
                        scores = target
                    else:
                        scores = np.r_[1,cross,previous,smooth]@w
                    candidates = sorted(set(range(E))-resident_next.keys(), key=lambda e: (-scores[e], e))[:staging]
                    threshold = {'oracle': 1, 'ridge65': .65}.get(mode, -float('inf'))
                    for e in candidates:
                        if scores[e] >= threshold:
                            slot = free.pop()
                            pending[e] = slot, worker.submit(read, (nl,e), slot)
                            stats['staged'] += 1
                    stats['predictor_s'] += perf_counter()-start
                stats['peak_owned_slots'] = max(stats['peak_owned_slots'], len(buffers)-len(free))
                if gap:
                    sleep(gap)
    finally:
        os.close(fd)
        for b in buffers:
            b.close()
    stats['wall_s'] = perf_counter()-started
    stats['bytes_returned'] = size*(stats['reads']+stats['staged']-stats['cancelled'])
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace_dir', type=Path)
    p.add_argument('--tokens', type=int, default=16)
    p.add_argument('--repeats', type=int, default=3)
    a = p.parse_args()
    heads = fit(sorted(a.trace_dir.glob('train-*.jsonl')))
    size = 128*1024
    modes = ('os_buffered', 'arena_demand', 'arena_reserved', 'ema', 'ridge65', 'oracle')
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/'bundles.bin'
        rng = np.random.default_rng(42)
        with path.open('wb') as f:
            for i in range((max(heads)+1)*E):
                f.write(i.to_bytes(8, 'little'))
                f.write(rng.bytes(size-8))
            f.flush()
            os.fsync(f.fileno())
        for ti, trace in enumerate(sorted(a.trace_dir.glob('test-*.jsonl'))):
            rows = [r for r in load(trace) if r['token'] < a.tokens]
            for gap in (0, 250, 1000):
                for rep in range(a.repeats):
                    for offset in range(len(modes)):
                        mode = modes[(offset+rep+ti)%len(modes)]
                        stats = replay(path, rows, heads, 20, 2, mode, gap/1e6, size)
                        expected = sum(r['layer']*E+e for r in rows for e in r['experts'])
                        if stats['checksum'] != expected:
                            raise RuntimeError('demand route mismatch')
                        print(json.dumps(dict(trace=trace.name, events=len(rows), gap_us=gap, rep=rep,
                                              mode=mode, bundle_bytes=size, **stats)), flush=True)


if __name__ == '__main__':
    main()
