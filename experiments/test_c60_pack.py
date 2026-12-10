import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import gguf
import numpy as np

from tools.c60_pack import pack


class C60Test(unittest.TestCase):
    def test_layout_and_source_preservation(self):
        with tempfile.TemporaryDirectory() as d:
            source, output = Path(d)/'input.gguf', Path(d)/'test.c60'
            w = gguf.GGUFWriter(source, 'falcon-h1')
            w.add_block_count(1)
            w.add_embedding_length(64)
            w.add_feed_forward_length(768)
            w.add_uint32('falcon-h1.ssm.state_size', 16)
            rng = np.random.default_rng(12)
            weights = [rng.normal(0,.06, shape).astype(np.float16)
                       for shape in [(768,64), (768,64), (64,768)]]
            for part, arr in zip(('gate','up','down'), weights):
                w.add_tensor(f'blk.0.ffn_{part}.weight', arr)
            w.add_tensor('blk.0.ssm_a', np.ones(64, dtype=np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            before = source.read_bytes()
            result = pack(source, output)
            self.assertEqual(result['units_per_layer'], 24)
            self.assertEqual(source.read_bytes(), before)
            with zipfile.ZipFile(output) as z:
                self.assertEqual(json.loads(z.read('manifest.json'))['source_sha256'],
                                 hashlib.sha256(before).hexdigest())
                with z.open('layer_0.npy') as f:
                    units = np.load(f, allow_pickle=False)
                for i, expected in enumerate([weights[0], weights[1], weights[2].T]):
                    np.testing.assert_array_equal(units[:, i].reshape(-1,64), expected)
            print(result)
            with self.assertRaises(FileExistsError):
                pack(source, output)
