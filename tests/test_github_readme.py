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


if __name__ == "__main__":
    unittest.main()
