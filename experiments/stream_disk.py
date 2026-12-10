"""Live O_DIRECT expert reads for a GGUF router trace; not live inference."""
import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import mmap
import os
from pathlib import Path
from time import perf_counter, sleep

import gguf

from tools.moe_tq1 import EXPERT


def offsets(model):
    reader = gguf.GGUFReader(model)
    result = {}
    for t in reader.tensors:
        if not EXPERT.fullmatch(t.name):
            continue
        layer = int(t.name.split('.')[1])
        if len(t.shape) != 3 or t.n_bytes % int(t.shape[2]):
            raise ValueError(f'Cannot split {t.name} into expert slices')
        length = int(t.n_bytes) // int(t.shape[2])
        for expert in range(int(t.shape[2])):
            result.setdefault((layer, expert), []).append((t.data_offset + expert * length, length))
    return result


def run(fd, index, events, slots, prefetch, gap):
    alignment = 4096
    cache = OrderedDict()
    pending = None
    counters = dict(bytes_read=0, payload_loaded=0, speculative_reads=0, speculative_hits=0,
                    demand_hits=0, demand_loads=0, unused_prefetches=0)
    digest = hashlib.sha256()
    previous = {}

    def read(key):
        blobs, physical = [], 0
        for offset, length in index[key]:
            start = offset // alignment * alignment
            shift = offset - start
            size = (shift + length + alignment - 1) // alignment * alignment
            with mmap.mmap(-1, size) as mem:
                n = os.preadv(fd, [mem], start)
                if n < shift + length:
                    raise OSError(f'Short direct read at offset {offset}')
                physical += n
                blobs.append(mem[shift:shift + length])
        # Digest is verification instrumentation, included in both timings.
        hash_value = hashlib.sha256()
        for blob in blobs:
            hash_value.update(blob)
        return blobs, physical, hash_value.digest()

    def harvest():
        nonlocal pending
        key, future, speculative = pending
        blobs, physical, checksum = future.result()
        cache[key] = (blobs, checksum, speculative)
        counters['bytes_read'] += physical
        counters['payload_loaded'] += sum(map(len, blobs))
        pending = None

    def request(pool, key, speculative):
        # A pending read reserves a slot just like a resident entry.
        nonlocal pending
        while len(cache) >= slots:
            _, (_, _, unused) = cache.popitem(last=False)
            counters['unused_prefetches'] += unused
        pending = key, pool.submit(read, key), speculative
        counters['speculative_reads'] += speculative

    started = perf_counter()
    wait = 0.
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i, event in enumerate(events):
            if pending and pending[1].done():
                harvest()
            layer = event['layer']
            for expert in sorted(event['experts']):
                key = layer, expert
                if key not in cache:
                    start = perf_counter()
                    if pending:
                        harvest()
                    if key not in cache:
                        counters['demand_loads'] += 1
                        request(pool, key, False)
                        harvest()
                    wait += perf_counter() - start
                else:
                    counters['demand_hits'] += 1
                blobs, checksum, speculative = cache[key]
                counters['speculative_hits'] += speculative
                digest.update(checksum)
                cache[key] = blobs, checksum, False
                cache.move_to_end(key)
            previous[layer] = event['experts']
            if prefetch and pending is None and i + 1 < len(events):
                next_layer = events[i + 1]['layer']
                for expert in sorted(previous.get(next_layer, ())):
                    key = next_layer, expert
                    if key not in cache:
                        request(pool, key, True)
                        break
            if gap and i + 1 < len(events):
                sleep(gap)
        if pending:
            harvest()
    counters['unused_prefetches'] += sum(speculative for _, _, speculative in cache.values())
    return dict(**counters, elapsed_ms=(perf_counter() - started) * 1000,
                demand_wait_ms=wait * 1000, request_digest=digest.hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('trace', type=Path)
    p.add_argument('--slots', type=int, default=4)
    p.add_argument('--gap-us', type=float, default=100.)
    p.add_argument('--trials', type=int, default=3)
    args = p.parse_args()
    if args.slots < 1 or args.trials < 1 or not 0 <= args.gap_us < float('inf'):
        p.error('Need positive slots/trials and finite nonnegative gap')
    index = offsets(args.model)
    events = [json.loads(line) for line in args.trace.read_text().splitlines() if line.strip()]
    if not events or any((e['layer'], j) not in index for e in events for j in e['experts']):
        p.error('Trace does not match expert offsets')
    max_slot = max(sum(length for _, length in slices) for slices in index.values())
    fd = os.open(args.model, os.O_RDONLY | os.O_DIRECT)
    try:
        rows = []
        for i in range(args.trials):
            for prefetch in (False, True) if i % 2 == 0 else (True, False):
                rows.append(dict(trial=i, policy='previous' if prefetch else 'demand',
                                 **run(fd, index, events, args.slots, prefetch, args.gap_us * 1e-6)))
    finally:
        os.close(fd)
    if len({row['request_digest'] for row in rows}) != 1:
        raise RuntimeError('Requested expert bytes differed across runs')
    print(json.dumps(dict(file_bytes=args.model.stat().st_size, slots=args.slots,
                          cache_payload_limit=args.slots * max_slot, events=len(events),
                          gap_us=args.gap_us, trials=rows), indent=2))


if __name__ == '__main__':
    main()
