"""Black-box checks requiring only the Python standard library."""
import json
import math
import os
import random
import unittest
from http.client import HTTPConnection
from pathlib import Path

HOST = os.getenv("TARGET", "127.0.0.1:8080")
BASE = "/v2/models/mnist"
REF = json.loads(Path(__file__).with_name("reference.json").read_text())


def call(path, body=None, status=200):
    conn = HTTPConnection(HOST, timeout=10)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            conn.request("POST", path, raw, {"Content-Type": "application/json"})
        response = conn.getresponse()
        result = json.loads(response.read())
        assert response.status == status, (path, response.status, result)
        if status >= 400:
            assert isinstance(result.get("error"), str) and result["error"]
        return result
    finally:
        conn.close()


class Contract(unittest.TestCase):
    def test_metadata(self):
        for path in ("/v2", "/v2/"):
            info = call(path)
            self.assertTrue(info["name"] and info["version"])
            self.assertIsInstance(info["extensions"], list)
        self.assertTrue(call("/v2/health/live")["live"])
        self.assertTrue(call("/v2/health/ready")["ready"])
        self.assertEqual(call("/v2/repository/index", {})[0]["name"], "mnist")
        model = call(BASE)
        self.assertEqual(call("/v2/models")["models"], [model])
        self.assertEqual(model["versions"], ["1"])
        self.assertEqual(model["platform"], "onnx_onnxv1")
        for path in (BASE, BASE + "/versions/1"):
            self.assertEqual(call(path), model)
            self.assertEqual(call(path + "/ready"), {"name": "mnist", "ready": True})
        for path in ("/v2/models/unknown", BASE + "/versions/999"):
            call(path, status=404)
            call(path + "/ready", status=404)
            call(path + "/infer", {}, 404)

    def test_reference(self):
        meta = call(BASE)
        flat = REF["input"]
        nested = [[[flat[i:i + 28] for i in range(0, 784, 28)]]]
        for path, data in [(BASE, flat), (BASE + "/versions/1", nested)]:
            req = {"id": "тест-42", "inputs": [{**meta["inputs"][0], "data": data}],
                   "parameters": {"trace": True}, "outputs": [{"name": "logits"}]}
            result = call(path + "/infer", req)
            self.assertEqual(result["id"], req["id"])
            self.assertEqual(result["model_version"], "1")
            self.assertEqual(result["model_name"], meta["name"])
            out, = result["outputs"]
            actual = out.pop("data")
            self.assertEqual(out, meta["outputs"][0])
            self.assertEqual(len(actual), 10)
            for received, expected in zip(actual, REF["expected"]):
                self.assertAlmostEqual(received, expected, delta=0.0002)

    def test_valid_from_metadata(self):
        rng = random.Random(42)
        meta = call(BASE)
        inp, = meta["inputs"]
        for _ in range(32):
            data = [rng.uniform(-100, 100) for _ in range(math.prod(inp["shape"]))]
            response = call(BASE + "/infer", {"inputs": [{**inp, "data": data}]})
            out, = response["outputs"]
            logits = out.pop("data")
            self.assertEqual(out, meta["outputs"][0])
            self.assertEqual(len(logits), math.prod(out["shape"]))
            self.assertTrue(all(map(math.isfinite, logits)))

    def test_errors(self):
        t = {**call(BASE)["inputs"][0], "data": [0] * 784}
        req = {"inputs": [t]}
        invalid = [b"", b"{", b"\xff", b"[" * 5000, [], {}, {"inputs": [t, t]},
                   {"inputs": [None]}, {**req, "outputs": [{"name": "wrong"}]},
                   {**req, "outputs": "logits"}, {**req, "id": 0}, {**req, "id": "\ud800"},
                   {**req, "parameters": {"a": {}}}, {**req, "parameters": []}]
        for field, variants in {
            "shape": [None, [], [784], [1, 1, 28, -1], [1, True, 28, 28], [1.0, 1, 28, 28]],
            "name": [None, "picture"], "datatype": ["INT32", 1],
            "data": [[], [0] * 783, [0] * 785, [[], []], None, "0"] +
                    [[x] + [0] * 783 for x in (None, True, "1", 1e40, math.nan, math.inf, [])]
        }.items():
            for value in variants:
                invalid.append({"inputs": [{**t, field: value}]})
        for item in invalid:
            call(BASE + "/infer", item, 400)
        call(BASE + "/infer", b" " * (1024 * 1024 + 1), 413)
        self.assertTrue(call("/v2/health/ready")["ready"])
        call(BASE + "/infer", req)
        print(f"Checked {len(invalid) + 1} malformed requests and recovery")


if __name__ == "__main__":
    unittest.main(verbosity=2)
