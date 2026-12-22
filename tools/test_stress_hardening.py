"""The defects the 2026-11-07 stress run found stay fixed.

The HTTP checks use a real listening socket because the bugs were about what the
client saw on the wire; the recorder and gate checks use the real objects because
they are about memory growth and recursion limits, not a copied rule.
"""
from __future__ import annotations

import http.client
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "dofus-network"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import gate as gate_module  # noqa: E402
from agent import serve  # noqa: E402
from agent.gate import RuleGate  # noqa: E402
from agent.recorder import TrajectoryRecorder, _redact_copy  # noqa: E402
from agent.runtime import AgentRuntime  # noqa: E402
from agent.schema import validate_call  # noqa: E402


class SchemaTests(unittest.TestCase):
    def test_a_non_object_args_is_a_json_error_not_a_dropped_socket(self):
        for bad in ("ab", 3, ["x"]):
            with self.subTest(args=bad):
                ok, error = validate_call("state.snapshot", bad)
                self.assertFalse(ok)
                self.assertIn("JSON object", error)

    def test_a_valid_object_still_validates(self):
        ok, args = validate_call("state.snapshot", {})
        self.assertTrue(ok)


class GateGrowthTests(unittest.TestCase):
    def test_the_miss_table_evicts_instead_of_growing_with_observations(self):
        old = gate_module.MAX_MISS_KEYS
        gate_module.MAX_MISS_KEYS = 50
        try:
            g = RuleGate()
            for i in range(500):
                g.observe("nav.goto", {"cell": i}, "noop")
            self.assertLessEqual(len(g._misses), 50)
        finally:
            gate_module.MAX_MISS_KEYS = old


class RedactionDepthTests(unittest.TestCase):
    def test_a_deep_secret_is_redacted_without_recursion(self):
        node = {"password": "hunter2"}
        for _ in range(1500):
            node = {"child": node}
        out = _redact_copy(node)
        leaf = out
        while isinstance(leaf, dict) and "child" in leaf:
            leaf = leaf["child"]
        self.assertEqual(leaf["password"], "[redacted]")

    def test_a_clean_subtree_keeps_its_identity(self):
        clean = {"a": [1, 2, 3]}
        node = {"password": "hunter2", "clean": clean}
        out = _redact_copy(node)
        self.assertIs(out["clean"], clean)


class HttpWireTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="stress-hardening-")
        recorder = TrajectoryRecorder(root=Path(cls.tmp.name))
        runtime = AgentRuntime(recorder=recorder, instance="stress")
        cls.server = serve.AgentHTTPServer(("127.0.0.1", 0), runtime, recorder)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.tmp.cleanup()

    def setUp(self):
        self._patch = patch.object(serve, "local_secret", return_value="stress-token")
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def _connection(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)

    def _health(self, conn):
        conn.request("GET", "/agent/health", headers={
            "Authorization": "Bearer stress-token",
        })
        return conn.getresponse()

    def test_the_handler_bounds_a_half_open_body_and_the_thread_cap(self):
        self.assertEqual(serve.AgentRequestHandler.timeout, 15)
        self.assertEqual(serve.AgentHTTPServer.max_concurrent_requests, 512)

    def test_a_rejected_body_closes_its_connection_instead_of_desyncing_it(self):
        conn = self._connection()
        conn.putrequest("POST", "/agent/execute")
        conn.putheader("Authorization", "Bearer stress-token")
        conn.putheader("Content-Type", "text/plain")
        conn.putheader("Content-Length", "40")
        conn.endheaders()
        conn.send(b"short")
        bad = conn.getresponse()
        self.assertEqual(bad.status, 415)
        bad.read()
        # `_send_fail` marks the handler close-only; the observable contract is
        # that the peer sees EOF rather than a second response parsed from the
        # five unread bytes.
        self.assertEqual(conn.sock.recv(1), b"")
        conn.close()

        # The next request is served normally on a fresh connection. Before the fix,
        # the unread five bytes were parsed as another request on the same socket.
        conn2 = self._connection()
        good = self._health(conn2)
        self.assertEqual(good.status, 200)
        self.assertIn(b'"status":"ok"', good.read())
        conn2.close()


if __name__ == "__main__":
    unittest.main(verbosity=1)
