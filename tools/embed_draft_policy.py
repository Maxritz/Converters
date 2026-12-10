"""Copy an unsplit GGUF with bounded, opt-in draft-policy metadata."""
import argparse
from pathlib import Path

import gguf
from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata

KEY = 'experimental.draft_policy'


def pack(source, output, book, caps, minimum=4):
    reader = gguf.GGUFReader(source)
    if 'split.count' in reader.fields or KEY in reader.fields:
        raise ValueError('expected an unsplit GGUF without an existing policy')
    if not 1 <= len(caps) <= 32 or any(not 0 <= c <= 31 for c in caps) or minimum not in (0, 2, 3, 4):
        raise ValueError('invalid policy schedule or minimum match')
    vocab = reader.get_field('tokenizer.ggml.tokens')
    if vocab is None:
        raise ValueError('GGUF has no standard token vocabulary')
    rows = []
    for line in book.splitlines():
        fields = list(map(int, line.split()))
        if not fields:
            continue
        n = fields[0]
        if not 2 <= n <= 4 or len(fields) <= n + 1:
            raise ValueError('invalid phrase key')
        m = fields[n + 1]
        if not 1 <= m <= 31 or len(fields) != n + m + 2 or any(
                not 0 <= t < len(vocab.data) for t in fields[1:n+1] + fields[n+2:]):
            raise ValueError('invalid phrase continuation')
        rows.append(' '.join(map(str, fields)))
    policy = ' '.join(map(str, [1, minimum, len(caps), *caps, len(rows)])) + '\n' + '\n'.join(rows)
    if len(policy) > 16384 or len(rows) > 256:
        raise ValueError('policy too large')
    with Path(output).open('xb'):
        pass
    try:
        writer = gguf.GGUFWriter(output, reader.get_field('general.architecture').contents(), endianess=reader.endianess)
        alignment = reader.get_field('general.alignment')
        if alignment is not None:
            writer.data_alignment = alignment.contents()
        copy_with_new_metadata(reader, writer, {KEY: MetadataDetails(gguf.GGUFValueType.STRING, policy)}, [])
    except BaseException:
        Path(output).unlink()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('book', type=Path, help='phrase book built for this exact GGUF tokenizer')
    parser.add_argument('--caps', default='3,2,2')
    parser.add_argument('--minimum', type=int, default=4)
    args = parser.parse_args()
    pack(args.source, args.output, args.book.read_text(), list(map(int, args.caps.split(','))), args.minimum)
