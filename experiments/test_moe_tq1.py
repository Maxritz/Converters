import tempfile
import unittest
from pathlib import Path

import gguf
import numpy as np

from tools.moe_tq1 import convert


class ExpertConversion(unittest.TestCase):
    def test_preservation_and_standard_decode(self):
        with tempfile.TemporaryDirectory() as work:
            src, dst = (Path(work) / name for name in ('source.gguf', 'output.gguf'))
            rng = np.random.default_rng(42)
            experts = rng.standard_normal((2, 3, 256)).astype('float16')
            router = rng.standard_normal((2, 256)).astype('float32')
            w = gguf.GGUFWriter(src, 'llama')
            w.add_expert_count(2)
            w.add_token_list(['a', 'é'])
            w.add_custom_alignment(64)
            w.add_tensor('blk.0.ffn_gate_inp.weight', router)
            w.add_tensor('blk.0.ffn_up_exps.weight', experts)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            self.assertEqual(convert(src, dst), 1)
            out = gguf.GGUFReader(dst)
            self.assertEqual(out.alignment, 64)
            self.assertEqual(out.get_field('tokenizer.ggml.tokens').contents(), ['a', 'é'])
            r, t = out.tensors
            self.assertEqual(r.tensor_type, gguf.GGMLQuantizationType.F32)
            self.assertEqual(r.data.tobytes(), router.tobytes())
            self.assertEqual(t.tensor_type, gguf.GGMLQuantizationType.TQ1_0)
            self.assertEqual(tuple(t.shape[::-1]), experts.shape)
            np.testing.assert_array_equal(t.data, gguf.quants.quantize(experts.astype(np.float32), t.tensor_type))
            with self.assertRaises(FileExistsError):
                convert(src, dst)


if __name__ == '__main__':
    unittest.main()
