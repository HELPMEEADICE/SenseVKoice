"""Smoke tests run with python -m unittest discover -s tools/pack."""
import tempfile
import unittest
from pathlib import Path

from pack import keep_float, pack


class PackingTests(unittest.TestCase):
    def test_precision_policy(self):
        for name in (
            "embed.weight",
            "encoder.encoders0.0.norm1.weight",
            "encoder.tp_encoders.1.norm2.bias",
            "encoder.after_norm.bias",
            "encoder.tp_norm.weight",
            "encoder.encoders.48.feed_forward.w_2.weight",
            "encoder.encoders.48.feed_forward.w_1.bias",
        ):
            self.assertTrue(keep_float(name), name)
        for name in (
            "encoder.encoders.48.self_attn.linear_out.weight",
            "encoder.encoders.47.feed_forward.w_2.bias",
            "ctc.ctc_lo.weight",
        ):
            self.assertFalse(keep_float(name), name)

    def test_preserve_existing_on_bad_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors").write_bytes(b"corrupt source")
            cache = root / "model.fp16.safetensors"
            cache.write_bytes(b"previous checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                pack(root)
            self.assertEqual(cache.read_bytes(), b"previous checkpoint")


if __name__ == "__main__":
    unittest.main()
