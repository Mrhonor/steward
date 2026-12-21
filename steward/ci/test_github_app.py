"""Exercise real RS256 signatures against an in-memory GitHub API substitute."""

from datetime import datetime, timezone
import json
from pathlib import Path
import time
import unittest
from unittest.mock import MagicMock, patch

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
import jwt

import github_app


REPO = "example/steward"
REPO_ID = 1433784089
CLIENT = "Iv1.test"


def response(status, payload):
    reply = MagicMock(status=status)
    reply.__enter__.return_value = reply
    reply.read.return_value = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return reply


class GitHubAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def setUp(self):
        self.root = Path("credentials")
        self.files = {"github-client-id": CLIENT + "\n", "github-installation-id": "42\n"}
        self.patch(Path, "read_text", autospec=True,
                   side_effect=lambda path, encoding: self.files[path.name])
        self.patch(Path, "read_bytes", autospec=True, side_effect=lambda path: {
            "github-app-key.pem": self.key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                serialization.NoEncryption()),
        }[path.name])
        self.now = int(time.time())
        self.clock = self.patch(github_app, "time").time
        self.clock.return_value = self.now
        self.client = self.patch(github_app, "HTTPSConnection")
        self.connection = self.client.return_value

    def patch(self, obj, attr, **kwargs):
        replacement = patch.object(obj, attr, **kwargs)
        self.addCleanup(replacement.stop)
        return replacement.start()

    def grant(self, value="ghs_test.payload.signature", **changes):
        expiry = datetime.fromtimestamp(self.clock.return_value + 3600, timezone.utc)
        return response(201, {
            "token": value, "expires_at": expiry.isoformat().replace("+00:00", "Z"),
            "permissions": {"statuses": "write", "metadata": "read"},
            "repositories": [{"id": REPO_ID, "full_name": REPO}],
        } | changes)

    def check_jwt(self, headers):
        scheme, encoded = headers["Authorization"].split()
        self.assertEqual(scheme, "Bearer")
        claims = jwt.decode(encoded, self.key.public_key(), algorithms=["RS256"], issuer=CLIENT)
        self.assertEqual(claims["iat"], self.now - 60)
        self.assertGreater(claims["exp"], self.now)
        self.assertLessEqual(claims["exp"] - claims["iat"], 600)

    def test_lookup_needs_only_app_credentials(self):
        del self.files["github-installation-id"]
        self.connection.getresponse.return_value = response(200, {"id": 42})
        self.assertEqual(github_app.lookup_installation(self.root, REPO), 42)
        self.client.assert_called_once_with("api.github.com", timeout=15)
        method, path, body, headers = self.connection.request.call_args.args
        self.assertEqual((method, path, body), ("GET", "/repos/example/steward/installation", None))
        self.check_jwt(headers)
        self.connection.close.assert_called_once()

    def test_token_scope_cache_early_refresh_and_invalidation(self):
        app = github_app.GitHubApp(self.root, REPO, REPO_ID)
        self.connection.getresponse.return_value = self.grant()
        self.assertEqual(app.token(), "ghs_test.payload.signature")
        method, path, body, headers = self.connection.request.call_args.args
        self.assertEqual((method, path), ("POST", "/app/installations/42/access_tokens"))
        self.assertEqual(json.loads(body), {"repository_ids": [REPO_ID], "permissions": {"statuses": "write"}})
        self.check_jwt(headers)
        self.clock.return_value += 3539
        self.assertEqual(app.token(), "ghs_test.payload.signature")
        self.assertEqual(self.client.call_count, 1)
        self.clock.return_value += 1
        self.connection.getresponse.return_value = self.grant("fresh")
        self.assertEqual(app.token(), "fresh")
        app.invalidate()
        self.connection.getresponse.return_value = self.grant("after-401")
        self.assertEqual(app.token(), "after-401")
        self.assertEqual(self.client.call_count, 3)

    def test_untrusted_identifiers_cannot_select_a_different_path(self):
        for repo in ("https://example.org", "owner/..", "owner/repo?query", "owner/repo/extra"):
            with self.assertRaises(ValueError):
                github_app.lookup_installation(self.root, repo)
        for repo_id in (0, False, "1"):
            with self.assertRaises(ValueError):
                github_app.GitHubApp(self.root, REPO, repo_id)
        self.files["github-installation-id"] = "../100"
        with self.assertRaises(ValueError):
            github_app.GitHubApp(self.root, REPO, REPO_ID)
        self.client.assert_not_called()

    def test_lookup_rejects_malformed_responses(self):
        for payload in (b"bad", [], {}, {"id": True}, {"id": -1}, {"id": "42"}, b"x" * 300000):
            self.connection.getresponse.return_value = response(200, payload)
            with self.assertRaises(RuntimeError):
                github_app.lookup_installation(self.root, REPO)

    def test_invalid_grants_are_never_cached(self):
        app = github_app.GitHubApp(self.root, REPO, REPO_ID)
        for changes in ({"token": ""}, {"token": "bad\r\nHeader: value"}, {"expires_at": "invalid"},
                        {"expires_at": "2020-01-01T00:00:00Z"}, {"expires_at": "2090-01-01T00:00:00"},
                        {"repositories": [{"id": 2}]}, {"repositories": [{"id": REPO_ID}, {"id": 3}]},
                        {"permissions": {"statuses": "write", "contents": "write"}}):
            self.connection.getresponse.return_value = self.grant(**changes)
            with self.assertRaises(RuntimeError):
                app.token()
        self.connection.getresponse.return_value = self.grant("recovered")
        self.assertEqual(app.token(), "recovered")

    def test_redirect_and_rejection_never_forward_or_read_the_error_body(self):
        app = github_app.GitHubApp(self.root, REPO, REPO_ID)
        for status in (302, 401, 403):
            rejected = response(status, {"message": "sensitive"})
            self.connection.getresponse.return_value = rejected
            with self.assertRaisesRegex(RuntimeError, f"^GitHub App returned HTTP {status}$"):
                app.token()
            rejected.read.assert_not_called()
        self.assertEqual(self.connection.request.call_count, 3)

    def test_signing_and_transport_errors_do_not_expose_credentials(self):
        app = github_app.GitHubApp(self.root, REPO, REPO_ID)
        with patch.object(jwt, "encode", side_effect=ValueError("sensitive")):
            with self.assertRaisesRegex(RuntimeError, "^Cannot sign GitHub App JWT") as failure:
                app.token()
            self.assertNotIn("sensitive", str(failure.exception))
        self.client.assert_not_called()
        self.connection.request.side_effect = OSError("sensitive")
        with self.assertRaisesRegex(RuntimeError, "^GitHub App request failed$"):
            app.token()
        self.connection.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
