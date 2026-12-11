import base64
import json
import unittest
from unittest.mock import MagicMock, patch

import github_readme


class GitHubReadmeTests(unittest.TestCase):
    @patch("github_readme._github_json")
    def test_fetch_pins_readme_to_commit(self, get_json):
        commit = "a" * 40
        get_json.side_effect = [
            {"default_branch": "main"},
            {"object": {"sha": commit}},
            {"path": "docs/README.md", "encoding": "base64", "content": base64.b64encode(b"# Hello").decode()},
        ]
        name, text, source = github_readme.fetch_readme("https://github.com/Owner/Repo")
        self.assertEqual((name, text), ("GitHub:owner/repo", "# Hello"))
        self.assertEqual(source, f"https://github.com/Owner/Repo/blob/{commit}/docs/README.md")
        self.assertEqual(get_json.call_args_list[2].args[1], {"ref": commit})

    @patch("github_readme._github_json")
    def test_rejects_invalid_urls_before_network_access(self, get_json):
        for url in [
            "http://github.com/owner/repo", "https://github.com.evil.example/owner/repo",
            "https://github.com/owner/repo/blob/main/README.md", "https://github.com/owner/repo?x=1",
            "https://github.com/../repo", "https://user@github.com/owner/repo",
        ]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                github_readme.fetch_readme(url)
        get_json.assert_not_called()

    @patch("github_readme._github_json")
    def test_rejects_invalid_readme(self, get_json):
        get_json.side_effect = [
            {"default_branch": "main"}, {"object": {"sha": "a" * 40}},
            {"path": "README.md", "encoding": "base64", "content": "!"},
        ]
        with self.assertRaises(ValueError):
            github_readme.fetch_readme("https://github.com/a/b")

    @patch("github_readme.requests.get")
    def test_http_errors_and_size_are_reported(self, get):
        response = MagicMock()
        get.return_value.__enter__.return_value = response
        response.status_code = 404
        with self.assertRaisesRegex(RuntimeError, "404"):
            github_readme.fetch_readme("https://github.com/a/b")
        response.status_code = 200
        response.iter_content.return_value = [b"x" * (github_readme.MAX_RESPONSE_BYTES + 1)]
        with self.assertRaisesRegex(ValueError, "過大"):
            github_readme.fetch_readme("https://github.com/a/b")
        response.iter_content.return_value = [json.dumps({"sha": "a" * 40}).encode()]
        self.assertEqual(github_readme._github_json("https://api.github.com/test"), {"sha": "a" * 40})

    @patch("github_readme._github_json")
    @patch("github_readme._github_response")
    def test_history_is_pinned_to_indexed_commit_and_path(self, response, get_json):
        current, previous = "a" * 40, "b" * 40
        response.return_value = [{
            "sha": previous, "commit": {"message": "Update", "author": {"date": "2025-01-01"}}
        }]
        get_json.return_value = {"encoding": "base64", "content": base64.b64encode(b"old readme").decode()}
        revisions = github_readme.fetch_history(f"https://github.com/owner/repo/blob/{current}/docs/README.md")
        self.assertEqual(response.call_args.args[1], {"path": "docs/README.md", "sha": current, "per_page": "3"})
        self.assertEqual(get_json.call_args.args[1], {"ref": previous})
        self.assertEqual(revisions[0]["text"], "old readme")
        self.assertIn(f"/blob/{previous}/docs/README.md", revisions[0]["source_url"])

    @patch("github_readme._github_response")
    def test_history_rejects_untrusted_source_before_network(self, response):
        for url in [
            "https://github.com.evil.example/a/b/blob/" + "a" * 40 + "/README.md",
            "https://github.com/a/b/blob/main/README.md",
            "https://github.com/a/b/blob/" + "a" * 40 + "/%2E%2E/secret",
        ]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                github_readme.fetch_history(url)
        response.assert_not_called()


if __name__ == "__main__":
    unittest.main()
