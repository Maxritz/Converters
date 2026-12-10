"""Verify source binding and extract packed FP32 bytes for the experimental CPU op."""
import hashlib
import json
import sys
import zipfile

import numpy as np

if __name__ == '__main__':
    source, sidecar, output = sys.argv[1:]
    with open(source, 'rb') as src, zipfile.ZipFile(sidecar) as z:
        m = json.loads(z.read('manifest.json'))
        q4 = m['format'] == 'c60-layout-q4_0-v1'
        if m['format'] not in ('c60-layout-poc-v1', 'c60-layout-q4_0-v1') or m['block'] != 32 or hashlib.file_digest(src, 'sha256').hexdigest() != m['source_sha256']:
            raise ValueError('incompatible sidecar or source hash mismatch')
        with open(output, 'xb') as out:
            for i in range(m['layers']):
                with z.open(f'layer_{i}.npy') as f:
                    a = np.load(f, allow_pickle=False)
                width = m['hidden']
                if q4 and width % 32:
                    raise ValueError('unaligned Q4_0 width')
                width = width//32*18 if q4 else width
                dtype = np.dtype('uint8' if q4 else '<f4')
                if a.dtype != dtype or a.shape != (m['intermediate']//32, 3, 32, width) or not np.isfinite(a).all():
                    raise ValueError(f'invalid layer {i}')
                a.tofile(out)
