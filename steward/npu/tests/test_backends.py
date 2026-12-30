"""CPU-only contract tests; no checkpoint, server or accelerator is initialized."""

import contextlib
import io
import tempfile
import unittest
from types import SimpleNamespace

import torch
from steward_npu.perception import sam3_api_srv as service
from steward_npu.perception.graph_accel import clone, signature, update


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.checkpoint = tempfile.NamedTemporaryFile()
        self.args = ["--ckpt", self.checkpoint.name]

    def tearDown(self):
        self.checkpoint.close()

    def test_import_does_not_initialize_runtime(self):
        self.assertFalse(hasattr(service, "ACCEL"))
        self.assertEqual(service.ALL, [])

    def test_explicit_checkpoint_devices_and_memory(self):
        args = service.parse_args(
            self.args
            + ["--device-type", "npu", "--devices", "0,2", "--memory-fraction", ".3"]
        )
        self.assertEqual(args.gpus, "0,2")
        self.assertEqual(args.memory_fraction, 0.3)

    def test_invalid_flags_fail_before_model_loading(self):
        cases = [
            [],
            self.args + ["--devices", "0,0"],
            self.args + ["--devices", "-1"],
            self.args + ["--memory-fraction", "0"],
            self.args + ["--device-type", "cuda", "--npu-graphs"],
            self.args + ["--device-type", "npu", "--npu-shared-geometry"],
            self.args + ["--device-type", "npu", "--npu-text-cache", "33"],
        ]
        for args in cases:
            with (
                self.subTest(args=args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                service.parse_args(args)

    def test_multipart_preserves_binary_image_and_options(self):
        body = b'--b\r\nContent-Disposition: form-data; name="file"\r\n\r\n\x00\xff\r\n--b\r\nContent-Disposition: form-data; name="options"\r\n\r\n{}\r\n--b--\r\n'
        self.assertEqual(
            service.parse_multipart("multipart/form-data; boundary=b", body),
            {"file": b"\x00\xff", "options": b"{}"},
        )


class GraphInputTests(unittest.TestCase):
    def test_static_graph_buffers_keep_addresses_while_values_change(self):
        source = {
            "input": SimpleNamespace(x=torch.tensor([1.0, 2.0])),
            "names": ["a", "b"],
        }
        static = clone(source)
        pointer = static["input"].x.data_ptr()
        self.assertNotEqual(pointer, source["input"].x.data_ptr())
        source["input"].x.add_(4)
        self.assertEqual(signature(source), signature(static))
        update(static, source)
        self.assertEqual(static["input"].x.data_ptr(), pointer)
        self.assertTrue(torch.equal(static["input"].x, source["input"].x))
        self.assertNotEqual(signature(source), signature({"input": torch.zeros(3)}))


if __name__ == "__main__":
    unittest.main()
