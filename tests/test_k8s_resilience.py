"""Enterprise Helm chart, air-gapped registry/digest pinning, and rollback zero-orphan contract tests."""
from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHART_DIR = ROOT / "charts" / "open-vgpu"
HELM = shutil.which("helm")


def _split_yaml_docs(rendered: str) -> list[dict[str, str]]:
    """Minimal zero-dependency parser extracting top-level apiVersion/kind/name/body per YAML doc."""
    docs: list[dict[str, str]] = []
    for raw in rendered.split("\n---"):
        lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not lines:
            continue
        meta: dict[str, str] = {"body": raw}
        in_metadata = False
        for ln in raw.splitlines():
            if ln.startswith("apiVersion:"):
                meta["apiVersion"] = ln.split(":", 1)[1].strip()
            elif ln.startswith("kind:"):
                meta["kind"] = ln.split(":", 1)[1].strip()
            elif ln.startswith("metadata:"):
                in_metadata = True
            elif in_metadata and ln and not ln[0].isspace():
                in_metadata = False
            elif in_metadata and ln.startswith("  name:") and "name" not in meta:
                meta["name"] = ln.split(":", 1)[1].strip().strip('"').strip("'")
        if "kind" in meta:
            docs.append(meta)
    return docs


def _helm_template(*extra_args: str) -> str:
    assert HELM is not None
    cmd = [HELM, "template", "open-vgpu", str(CHART_DIR), "--namespace", "open-vgpu-system", *extra_args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"helm template failed ({proc.returncode}):\n{proc.stderr}")
    return proc.stdout


@unittest.skipIf(HELM is None, "helm binary not installed in PATH")
class TestHelmEnterpriseAndRollbackResilience(unittest.TestCase):
    def test_chart_lints_strictly_and_renders_pdb_and_rolling_update(self) -> None:
        assert HELM is not None
        lint = subprocess.run([HELM, "lint", "--strict", str(CHART_DIR)], capture_output=True, text=True, check=False)
        self.assertEqual(lint.returncode, 0, lint.stderr + lint.stdout)

        rendered = _helm_template()
        docs = _split_yaml_docs(rendered)
        kinds = {d["kind"] for d in docs}
        self.assertEqual(kinds, {"ServiceAccount", "DaemonSet", "PodDisruptionBudget"})

        ds = next(d for d in docs if d["kind"] == "DaemonSet")["body"]
        self.assertIn("type: RollingUpdate", ds)
        self.assertIn("maxUnavailable: 1", ds)
        self.assertIn("minReadySeconds: 5", ds)
        self.assertIn("terminationGracePeriodSeconds: 30", ds)

        pdb = next(d for d in docs if d["kind"] == "PodDisruptionBudget")
        self.assertEqual(pdb["apiVersion"], "policy/v1")
        self.assertIn("maxUnavailable: 1", pdb["body"])

    def test_image_digest_pinning_and_airgapped_registry_override(self) -> None:
        digest_main = "sha256:" + ("a" * 64)
        digest_init = "sha256:" + ("b" * 64)
        rendered = _helm_template(
            "--set", "global.imageRegistry=airgap.enterprise.local:5000",
            "--set", "global.imagePullSecrets[0].name=airgap-regcred",
            "--set", f"image.digest={digest_main}",
            "--set", "initImage.repository=nodus-compute/open-vgpu/interposer",
            "--set", f"initImage.digest={digest_init}",
        )
        self.assertNotIn("ghcr.io", rendered)
        self.assertIn(f"airgap.enterprise.local:5000/nodus-compute/open-vgpu-k8s-plugin@{digest_main}", rendered)
        self.assertIn(f"airgap.enterprise.local:5000/nodus-compute/open-vgpu/interposer@{digest_init}", rendered)
        self.assertIn("name: airgap-regcred", rendered)

        # Invalid digest must fail closed
        assert HELM is not None
        bad = subprocess.run(
            [HELM, "template", "open-vgpu", str(CHART_DIR), "--set", "image.digest=invalid-digest"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("sha256:", bad.stderr)

    def test_helm_upgrade_and_clean_rollback_leaves_zero_orphans(self) -> None:
        v1_yaml = _helm_template("--set", "slicesPerGPU=4")
        v1_docs = _split_yaml_docs(v1_yaml)
        v1_ids = {(d["kind"], d.get("name", "")) for d in v1_docs}

        v2_yaml = _helm_template(
            "--set", "slicesPerGPU=8",
            "--set", "webhook.enabled=true",
            "--set", "dra.enabled=true",
            "--set", "metrics.enabled=true",
            "--set", "cleanup.enabled=true",
            "--set", "cleanup.nodeNames[0]=worker-1",
            "--set", "cleanup.nodeNames[1]=worker-2",
        )
        v2_docs = _split_yaml_docs(v2_yaml)
        v2_kinds = {d["kind"] for d in v2_docs}
        self.assertNotIn("CustomResourceDefinition", v2_kinds)
        self.assertIn("MutatingWebhookConfiguration", v2_kinds)
        self.assertIn("DeviceClass", v2_kinds)
        self.assertIn("Service", v2_kinds)
        self.assertIn("Job", v2_kinds)

        # Every resource added in v2 must carry Helm managed-by ownership label for clean rollback/delete
        for d in v2_docs:
            self.assertIn("app.kubernetes.io/managed-by: Helm", d["body"], f"{d['kind']} missing Helm ownership label")

        # Cleanup post-delete jobs must clean host libopenvgpu.so + SHM files and self-delete on success
        cleanup_jobs = [d for d in v2_docs if d["kind"] == "Job"]
        self.assertEqual(len(cleanup_jobs), 2)
        for cj in cleanup_jobs:
            self.assertIn('"helm.sh/hook": post-delete', cj["body"])
            self.assertIn("hook-succeeded", cj["body"])
            self.assertIn("rm -f /host-open-vgpu-lib/libopenvgpu.so", cj["body"])
            self.assertIn("/host-dev-shm/open-vgpu-*.shm", cj["body"])

        # Webhook must exclude kube-system to avoid control-plane drain deadlocks
        wh = next(d for d in v2_docs if d["kind"] == "MutatingWebhookConfiguration")["body"]
        self.assertIn("kube-system", wh)

        # Rollback back to v1 values reproduces v1 exactly with zero orphaned DRA/webhook/CRD resources
        rb_yaml = _helm_template("--set", "slicesPerGPU=4")
        self.assertEqual(rb_yaml, v1_yaml)
        rb_ids = {(d["kind"], d.get("name", "")) for d in _split_yaml_docs(rb_yaml)}
        self.assertEqual(rb_ids, v1_ids)


if __name__ == "__main__":
    unittest.main()
