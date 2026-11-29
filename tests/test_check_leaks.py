"""Adversarial unit tests for tools/check_leaks.py.

All synthetic fixtures are assembled dynamically via string joins so this test file itself
contains zero literal leak-pattern matches and needs zero scanner exemptions.
"""

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "check_leaks.py"
SPEC = importlib.util.spec_from_file_location("check_leaks", MODULE_PATH)
assert SPEC and SPEC.loader
check_leaks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_leaks)


class TestCheckLeaks(unittest.TestCase):
    def test_catches_nested_env_files(self) -> None:
        self.assertTrue(check_leaks.is_secret_env_path(".env"))
        self.assertTrue(check_leaks.is_secret_env_path("sub/dir/.env"))
        self.assertTrue(check_leaks.is_secret_env_path("infra/.env.prod"))
        self.assertFalse(check_leaks.is_secret_env_path(".env.example"))
        self.assertFalse(check_leaks.is_secret_env_path("sub/.env.example"))

    def test_catches_json_uuid_and_redacts_output(self) -> None:
        raw_uuid = "-".join(["12345678", "9abc", "def0", "1234", "56789abcdef0"])
        payload = f'{{"subscription": "{raw_uuid}"}}'.encode()
        probs = check_leaks.scan_bytes(payload, [], rel_path="config/sub.json")
        self.assertTrue(any("azure_sub_uuid" in p for p in probs))
        self.assertTrue(all(raw_uuid not in p for p in probs))

    def test_zero_file_exemptions_even_for_test_and_checker_paths(self) -> None:
        fake_node = "-".join(["aks", "gpupool", "99999999", "vmss000009"])
        for rel in ("tools/check_leaks.py", "tests/test_check_leaks.py"):
            probs = check_leaks.scan_bytes(fake_node.encode(), [], rel_path=rel)
            self.assertTrue(any("azure_vmss_node" in p for p in probs), f"exempted {rel}")
            self.assertTrue(all(fake_node not in p for p in probs))

    def test_catches_sas_pem_and_tokens_without_echo(self) -> None:
        sas = "https://acct.blob.core.windows.net/c?sv=2024&" + "sig=" + "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
        pem = "-----" + "BEGIN RSA PRIVATE KEY" + "-----\nabc\n-----END RSA PRIVATE KEY-----"
        gh_tok = "ghp_" + "0123456789abcdefghij0123456789"
        for sample, label in [(sas, "azure_sas_sig"), (pem, "private_key_pem"), (gh_tok, "api_or_token_secret")]:
            probs = check_leaks.scan_bytes(sample.encode(), [], rel_path="notes.txt")
            self.assertTrue(any(label in p for p in probs), f"missed {label}: {probs}")
            self.assertTrue(all(sample not in p for p in probs))

    def test_redacts_secret_in_filename_path(self) -> None:
        secret_acr = "realprodacr99" + ".azurecr.io"
        safe = check_leaks.safe_path_label(f"logs/{secret_acr}/out.txt", [])
        self.assertNotIn(secret_acr, safe)
        self.assertIn("<redacted-path", safe)
        # Also catch underscore-prefixed token filenames
        under_tok = "ghp_" + "0123456789abcdefghij0123456789"
        safe_tok = check_leaks.safe_path_label(f"backup_{under_tok}.txt", [])
        self.assertNotIn(under_tok, safe_tok)
        self.assertIn("<redacted-path", safe_tok)

    def test_parse_pre_push_stdin(self) -> None:
        sha1 = "a" * 40
        sha2 = "b" * 40
        zeros = "0" * 40
        raw = f"refs/heads/main {sha1} refs/heads/main {zeros}\nrefs/heads/del {zeros} refs/heads/del {sha2}\n"
        self.assertEqual(check_leaks.parse_pre_push_stdin(raw), [sha1])

    def test_collect_needles_reads_token_and_secret_keys(self) -> None:
        env = {
            "BENCH_ACR_NAME": "realregistry123",
            "CUSTOM_SAS": "secret-sas-val",
            "STORAGE_PASSWORD": "my-secret-password",
            "BENCH_NAMESPACE": "default",
        }
        needles = check_leaks.collect_needles(env)
        self.assertIn("realregistry123", needles)
        self.assertIn("secret-sas-val", needles)
        self.assertIn("my-secret-password", needles)
        self.assertNotIn("default", needles)

    def test_placeholder_allowlist_passes(self) -> None:
        sample = b"00000000-0000-0000-0000-000000000000 aks-gpupool-00000000-vmss000000 mypremiumacr.azurecr.io /Users/my-user"
        self.assertEqual(check_leaks.scan_bytes(sample, [], rel_path=".env.example"), [])

    def test_staged_and_detached_head_push_catches_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "1+test@users.noreply.github.com"], check=True)
            (repo / "README.md").write_text("clean\n")
            subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)
            # Detach HEAD and add a commit with a leaked token
            head_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            subprocess.run(["git", "-C", str(repo), "checkout", "--detach", head_sha], check=True, capture_output=True)
            leaked_tok = "ghp_" + "9876543210zyxwvutsrq9876543210"
            (repo / "leak.txt").write_text(f"token={leaked_tok}\n")
            subprocess.run(["git", "-C", str(repo), "add", "leak.txt"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "detached leak"], check=True, capture_output=True)
            detached_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            # 1) HEAD-only history scan (extra_revs=None) must catch detached HEAD
            head_probs = check_leaks.check_history(repo, [])
            self.assertTrue(any("api_or_token_secret" in p for p in head_probs))
            self.assertTrue(all(leaked_tok not in p for p in head_probs))
            # 2) Pre-push explicit SHA scan must also catch detached commit without echoing secret
            probs = check_leaks.check_history(repo, [], extra_revs=[detached_sha])
            self.assertTrue(any("api_or_token_secret" in p for p in probs))
            self.assertTrue(all(leaked_tok not in p for p in probs))
            # Also verify nested .env staged block
            (repo / "nested").mkdir()
            (repo / "nested" / ".env.local").write_text("SECRET_TOKEN=topsecret999\n")
            subprocess.run(["git", "-C", str(repo), "add", "nested/.env.local"], check=True)
            staged_probs = check_leaks.check_staged(repo, [])
            self.assertTrue(any("nested/.env.local" in p for p in staged_probs))


if __name__ == "__main__":
    unittest.main()
