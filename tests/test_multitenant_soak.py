"""End-to-end deterministic tests for scripts/soak/run_multitenant_soak.py."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOAK_SCRIPT = ROOT / "scripts" / "soak" / "run_multitenant_soak.py"

_SPEC = importlib.util.spec_from_file_location("run_multitenant_soak", SOAK_SCRIPT)
assert _SPEC and _SPEC.loader
soak = importlib.util.module_from_spec(_SPEC)
sys.modules["run_multitenant_soak"] = soak
_SPEC.loader.exec_module(soak)


class TestMultiTenantSoakHarness(unittest.TestCase):
    def test_vllm_and_sglang_deterministic_soak_reports_and_verification(self) -> None:
        for engine in ("vllm", "sglang"):
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as td:
                out_json = Path(td) / f"{engine}-report.json"
                out_md = Path(td) / f"{engine}-report.md"
                env = {**os.environ, "OPEN_VGPU_REPORT_SIGNING_KEY": "enterprise-ci-test-signing-key-v1"}
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(SOAK_SCRIPT),
                        "--mode",
                        "mock",
                        "--engine",
                        engine,
                        "--duration-sec",
                        "2.5",
                        "--sample-interval-sec",
                        "0.2",
                        "--interactive-concurrency",
                        "2",
                        "--batch-concurrency",
                        "2",
                        "--adversarial-concurrency",
                        "1",
                        "--out-json",
                        str(out_json),
                        "--out-md",
                        str(out_md),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
                self.assertTrue(out_json.is_file())
                self.assertTrue(out_md.is_file())

                report = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertEqual(report["verdict"], "PASS")
                self.assertEqual(report["config"]["engine"], engine)
                self.assertEqual(report["signature"]["algorithm"], "hmac-sha256")
                self.assertEqual(report["signature"]["trust_level"], "hmac-key-signed")

                for tenant in ("interactive", "batch"):
                    t = report["tenants"][tenant]
                    self.assertGreater(t["requests_succeeded"], 0)
                    self.assertEqual(t["success_rate"], 1.0)
                    self.assertLessEqual(t["ttft"]["p50_ms"], t["ttft"]["p95_ms"])
                    self.assertLessEqual(t["ttft"]["p95_ms"], t["ttft"]["p99_ms"])
                    self.assertLessEqual(t["itl"]["p50_ms"], t["itl"]["p95_ms"])
                    self.assertLessEqual(t["itl"]["p95_ms"], t["itl"]["p99_ms"])

                fc = report["fault_containment"]
                self.assertGreaterEqual(fc["faults_injected"], 3)
                self.assertEqual(fc["containment_rate"], 1.0)
                self.assertTrue(fc["post_fault_recovery_ok"])

                mem = report["memory_leak_analysis"]
                self.assertGreaterEqual(mem["sample_count"], 2)
                self.assertLessEqual(mem["slope_mib_per_min"], 16.0)

                md = out_md.read_text(encoding="utf-8")
                self.assertIn("open-vgpu Multi-Tenant Enterprise Soak & Acceptance Report", md)
                self.assertIn("TTFT p50 / p95 / p99", md)
                self.assertIn(report["signature"]["payload_sha256"], md)

                # Verify authentic signed JSON passes --verify-report
                ver = subprocess.run(
                    [sys.executable, str(SOAK_SCRIPT), "--verify-report", str(out_json)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(ver.returncode, 0, ver.stdout + ver.stderr)
                self.assertIn("VERIFIED hmac-sha256", ver.stdout)

                # Tampering a single field MUST fail verification closed!
                tampered = Path(td) / "tampered.json"
                bad_doc = json.loads(out_json.read_text(encoding="utf-8"))
                bad_doc["verdict"] = "TAMPERED"
                tampered.write_text(json.dumps(bad_doc), encoding="utf-8")
                bad_ver = subprocess.run(
                    [sys.executable, str(SOAK_SCRIPT), "--verify-report", str(tampered)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(bad_ver.returncode, 0)
                self.assertIn("mismatch", bad_ver.stdout)

    def test_canonical_digest_mode_without_hmac_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "canonical.json"
            out_md = Path(td) / "canonical.md"
            env = {k: v for k, v in os.environ.items() if k != "OPEN_VGPU_REPORT_SIGNING_KEY"}
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SOAK_SCRIPT),
                    "--mode",
                    "mock",
                    "--duration-sec",
                    "2.0",
                    "--sample-interval-sec",
                    "0.2",
                    "--out-json",
                    str(out_json),
                    "--out-md",
                    str(out_md),
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(report["signature"]["algorithm"], "sha256-canonical")
            ok, msg = soak.verify_signed_report(report)
            self.assertTrue(ok, msg)

    def test_negative_memory_leak_and_cascade_failure_gates_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Monotonic VRAM leak exceeds threshold -> FAIL (exit 2)
            leak_json = Path(td) / "leak.json"
            leak_md = Path(td) / "leak.md"
            p_leak = subprocess.run(
                [
                    sys.executable,
                    str(SOAK_SCRIPT),
                    "--mode",
                    "mock",
                    "--duration-sec",
                    "2.0",
                    "--sample-interval-sec",
                    "0.2",
                    "--max-leak-slope-mib-per-min",
                    "16",
                    "--mock-inject-leak-mib-per-min",
                    "240",
                    "--out-json",
                    str(leak_json),
                    "--out-md",
                    str(leak_md),
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(p_leak.returncode, 2, p_leak.stdout + p_leak.stderr)
            leak_rep = json.loads(leak_json.read_text(encoding="utf-8"))
            self.assertEqual(leak_rep["verdict"], "FAIL")
            leak_gate = next(g for g in leak_rep["acceptance_gates"] if g["name"] == "memory_leak_slope_mib_per_min")
            self.assertFalse(leak_gate["passed"])
            self.assertGreater(leak_rep["memory_leak_analysis"]["slope_mib_per_min"], 100.0)

            # 2. Uncontained adversarial cascade crashing sibling tenants -> FAIL (exit 2)
            casc_json = Path(td) / "cascade.json"
            casc_md = Path(td) / "cascade.md"
            p_casc = subprocess.run(
                [
                    sys.executable,
                    str(SOAK_SCRIPT),
                    "--mode",
                    "mock",
                    "--duration-sec",
                    "2.0",
                    "--sample-interval-sec",
                    "0.2",
                    "--mock-inject-cascade-failure",
                    "--out-json",
                    str(casc_json),
                    "--out-md",
                    str(casc_md),
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(p_casc.returncode, 2, p_casc.stdout + p_casc.stderr)
            casc_rep = json.loads(casc_json.read_text(encoding="utf-8"))
            self.assertEqual(casc_rep["verdict"], "FAIL")
            self.assertFalse(casc_rep["fault_containment"]["post_fault_recovery_ok"])


if __name__ == "__main__":
    unittest.main()
