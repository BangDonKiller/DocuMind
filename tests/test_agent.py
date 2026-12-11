import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import agent
import rag


def reply(value):
    return {"message": {"content": json.dumps(value, ensure_ascii=False)}}


def action(kind, query="", strategy="hybrid", document=""):
    return reply({"action": kind, "query": query, "strategy": strategy, "document": document})


def embedding(texts, model=rag.EMBED_MODEL):
    return [[1.0, 0.0] if "apple" in text.lower() else [0.0, 1.0] for text in texts]


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = rag.connect(Path(self.temp.name) / "index.sqlite3")
        self.addCleanup(self.db.close)
        with patch("rag.embed", side_effect=embedding):
            rag.index_document(self.db, "first.md", "apple first version")
            rag.index_pdf(self.db, "second.pdf", ["apple second version"])
            rag.index_document(self.db, "private.md", "apple unselected")

    @patch("rag.embed", side_effect=embedding)
    def test_agent_searches_selected_document_and_report_cites_page(self, _embed):
        responses = [
            action("search", "first limitations", "keyword", "first.md"),
            action("search", "apple", "keyword", "second.pdf"),
            action("finish"),
            reply({
                "findings": [{"kind": "比較與關聯", "text": "Both discuss apple", "citations": [1, 2]}],
                "gaps": [{"missing": "dataset distribution", "impact": "cause is unknown", "next_step": "compare distributions"}],
                "comparison": {"status": "inference", "text": "Both discuss apple.", "citations": [1, 2]},
            }),
        ]
        with patch("rag._post", side_effect=responses) as post:
            report = agent.investigate(self.db, "apple", ["first.md", "second.pdf"])
        self.assertIn("第 1 頁", report.markdown)
        self.assertIn("dataset distribution", report.markdown)
        self.assertIn("keyword", report.markdown)
        self.assertNotIn("private.md", report.markdown)
        self.assertNotIn("history", post.call_args_list[0].args[1]["format"]["properties"]["action"]["enum"])
        for call in post.call_args_list:
            self.assertNotIn("private.md", call.args[1]["messages"][1]["content"])

    @patch("rag.search")
    def test_two_document_analysis_searches_both_and_considers_weak_candidates(self, search):
        first = rag.Hit("first.md", "Method uses a fixed feature.", 1, 1, 0.31, 0.0, 0.01)
        second = rag.Hit("second.pdf", "Method adapts this feature.", 1, 1, 0.32, 0.0, 0.01, 2)

        def find(_db, _query, **kwargs):
            return [second] if kwargs["document"] == ["second.pdf"] else [first]

        search.side_effect = find
        with patch("rag._post", side_effect=[
            action("search", "fixed feature limitations", "semantic", "first.md"),
            action("search", "adaptive feature improvement", "semantic", "second.pdf"),
            action("finish"),
            reply({"findings": [{
                "kind": "跨文件推論", "text": "The adaptive feature may mitigate rigidity, but needs validation.",
                "citations": [1, 2],
            }], "gaps": [], "comparison": {
                "status": "inference", "text": "The adaptive feature may help.", "citations": [1, 2],
            }}),
        ]) as post:
            report = agent.investigate(self.db, "compare methods", ["first.md", "second.pdf"])
        self.assertEqual([item.name for item in report.evidence], ["first.md", "second.pdf"])
        self.assertTrue(all(item.weak for item in report.evidence))
        self.assertIn("推論", report.markdown)
        self.assertIn("第 2 頁", report.markdown)
        self.assertIn("弱相關候選，需核對", report.markdown)
        self.assertIn("weak_candidate", post.call_args.args[1]["messages"][1]["content"])
        self.assertEqual(search.call_args_list[1].kwargs["document"], ["first.md"])
        self.assertEqual(search.call_args_list[2].kwargs["document"], ["second.pdf"])

    def test_cross_document_inference_requires_both_sources(self):
        evidence = [
            agent.Evidence("first.md", "first premise", "line 1", None),
            agent.Evidence("second.md", "second premise", "line 1", None),
        ]
        result = {"findings": [{"kind": "跨文件推論", "text": "possible relationship", "citations": [1]}], "gaps": [],
                  "comparison": {"status": "not_requested", "text": "", "citations": []}}
        with self.assertRaisesRegex(RuntimeError, "至少兩份"):
            agent._render("compare", ["first.md", "second.md"], evidence, [], result)
        result["findings"][0]["citations"].append(2)
        self.assertIn("[1][2]", agent._render("compare", ["first.md", "second.md"], evidence, [], result))

    def test_comparison_requires_two_sources_or_states_uncertainty(self):
        evidence = [
            agent.Evidence("first.md", "first premise", "line 1", None),
            agent.Evidence("second.md", "second premise", "line 1", None),
        ]
        result = {"findings": [], "gaps": [{"missing": "validation", "impact": "unknown", "next_step": "test"}],
                  "comparison": {"status": "inference", "text": "could improve", "citations": [2]}}
        with self.assertRaisesRegex(RuntimeError, "至少兩份"):
            agent._render("compare", ["first.md", "second.md"], evidence, [], result)
        result["comparison"] = {"status": "insufficient", "text": "cannot determine", "citations": [1]}
        self.assertIn("尚無法確定", agent._render("compare", ["first.md", "second.md"], evidence, [], result))

    @patch("rag.embed", side_effect=embedding)
    def test_cross_document_retry_gives_source_specific_feedback(self, _embed):
        invalid = {
            "findings": [{"kind": "跨文件推論", "text": "possible relationship", "citations": [1]}],
            "gaps": [], "comparison": {"status": "inference", "text": "possible comparison", "citations": [1, 2]},
        }
        corrected = {
            "findings": [{"kind": "跨文件推論", "text": "possible relationship", "citations": [1, 2]}],
            "gaps": [], "comparison": {"status": "inference", "text": "possible comparison", "citations": [1, 2]},
        }
        with patch("rag._post", side_effect=[
            action("search", "apple one", "keyword", "first.md"),
            action("search", "apple two", "keyword", "second.pdf"),
            action("finish"), reply(invalid), reply(corrected),
        ]) as post:
            report = agent.investigate(self.db, "apple", ["first.md", "second.pdf"])
        self.assertIn("possible relationship [1][2]", report.markdown)
        retry_data = json.loads(post.call_args.args[1]["messages"][1]["content"])
        self.assertEqual(retry_data["validation_feedback"]["evidence_by_document"], {"first.md": [1], "second.pdf": [2]})

    @patch("rag.embed", side_effect=embedding)
    def test_repeated_bad_cross_document_finding_preserves_valid_results(self, _embed):
        invalid = {
            "findings": [
                {"kind": "事實", "text": "supported fact", "citations": [1]},
                {"kind": "跨文件推論", "text": "unsupported conclusion", "citations": [1]},
            ],
            "gaps": [], "comparison": {"status": "inference", "text": "supported comparison", "citations": [1, 2]},
        }
        with patch("rag._post", side_effect=[
            action("search", "apple one", "keyword", "first.md"),
            action("search", "apple two", "keyword", "second.pdf"),
            action("finish"), reply(invalid), reply(invalid),
        ]):
            report = agent.investigate(self.db, "apple", ["first.md", "second.pdf"])
        self.assertIn("supported fact [1]", report.markdown)
        self.assertIn("supported comparison [1][2]", report.markdown)
        self.assertNotIn("unsupported conclusion", report.markdown)
        self.assertIn("引用不足", report.markdown)
        self.assertLess(report.markdown.index("引用不足"), report.markdown.index("## 分析結果"))

    @patch("rag.embed", side_effect=embedding)
    def test_repeated_bad_comparison_is_reported_as_unconfirmed(self, _embed):
        invalid = {
            "findings": [{"kind": "事實", "text": "supported fact", "citations": [1]}],
            "gaps": [], "comparison": {"status": "inference", "text": "unsupported comparison", "citations": [2]},
        }
        with patch("rag._post", side_effect=[
            action("search", "apple one", "keyword", "first.md"),
            action("search", "apple two", "keyword", "second.pdf"),
            action("finish"), reply(invalid), reply(invalid),
        ]):
            report = agent.investigate(self.db, "apple", ["first.md", "second.pdf"])
        self.assertIn("supported fact [1]", report.markdown)
        self.assertNotIn("unsupported comparison", report.markdown)
        self.assertIn("尚無法確定", report.markdown)
        self.assertIn("引用不足", report.markdown)

    @patch("rag.search")
    def test_missing_second_document_does_not_invent_citations(self, search):
        first = rag.Hit("first.md", "first premise", 1, 1, 0.6, 0.0, 0.01)
        search.side_effect = lambda _db, _query, **kwargs: [] if kwargs["document"] == ["second.pdf"] else [first]
        invalid = {
            "findings": [{"kind": "跨文件推論", "text": "unsupported conclusion", "citations": [1]}],
            "gaps": [], "comparison": {"status": "inference", "text": "unsupported comparison", "citations": [1]},
        }
        with patch("rag._post", side_effect=[
            action("search", "first premise", "keyword", "first.md"),
            action("search", "second premise", "keyword", "second.pdf"),
            action("finish"), reply(invalid), reply(invalid),
        ]):
            report = agent.investigate(self.db, "compare", ["first.md", "second.pdf"])
        self.assertIn("尚無法確定", report.markdown)
        self.assertIn("引用不足", report.markdown)
        self.assertNotIn("unsupported", report.markdown)
        self.assertNotIn("[2]", report.markdown)

    @patch("rag.embed", side_effect=embedding)
    def test_repeated_bad_cross_document_finding_does_not_hide_invalid_citations(self, _embed):
        invalid = {
            "findings": [
                {"kind": "跨文件推論", "text": "unsupported conclusion", "citations": [1]},
                {"kind": "事實", "text": "invalid reference", "citations": [99]},
            ],
            "gaps": [], "comparison": {"status": "not_requested", "text": "", "citations": []},
        }
        with patch("rag._post", side_effect=[
            action("search", "apple one", "keyword", "first.md"),
            action("search", "apple two", "keyword", "second.pdf"),
            action("finish"), reply(invalid), reply(invalid),
        ]):
            with self.assertRaisesRegex(RuntimeError, "引用無效"):
                agent.investigate(self.db, "apple", ["first.md", "second.pdf"])

    @patch("rag.embed", side_effect=embedding)
    def test_two_document_search_cannot_finish_before_both_are_searched(self, _embed):
        with patch("rag._post", return_value=action("finish")):
            with self.assertRaisesRegex(RuntimeError, "無效"):
                agent.investigate(self.db, "apple", ["first.md", "second.pdf"])

    def test_duplicate_candidate_can_be_upgraded_without_changing_citation(self):
        evidence = []
        weak = rag.Hit("first.md", "text", 1, 1, 0.2, 0.0, 0.01)
        strong = rag.Hit("first.md", "text", 1, 1, 0.7, 0.0, 0.02)
        agent._add_hit(evidence, weak, None, weak=True)
        agent._add_hit(evidence, strong, None)
        self.assertEqual(len(evidence), 1)
        self.assertFalse(evidence[0].weak)
        self.assertEqual(evidence[0].cosine, 0.7)

    @patch("rag.embed", side_effect=embedding)
    def test_global_search_finds_relevant_document_in_large_selection(self, _embed):
        names = [f"paper-{i:03}.md" for i in range(100)]
        for i, name in enumerate(names):
            rag.index_document(self.db, name, "apple relevant" if i == 99 else "unrelated")
        evidence = []
        agent._search(self.db, "apple", names, "hybrid", evidence)
        self.assertIn("paper-099.md", [item.name for item in evidence])
        self.assertTrue(all(item.name in names for item in evidence))

    @patch("rag.embed", side_effect=embedding)
    def test_no_evidence_reports_gap_without_inventing_sources(self, _embed):
        with patch("rag._post", side_effect=[
            action("search", "unmatched", "keyword"),
            action("finish"),
            reply({"findings": [], "gaps": [{
                "missing": "dataset distributions", "impact": "cannot determine cause", "next_step": "collect statistics"
            }]}),
        ]):
            report = agent.investigate(self.db, "unmatched", ["first.md"])
        self.assertEqual(report.evidence, [])
        self.assertIn("cannot determine cause", report.markdown)
        self.assertIn("沒有引用來源", report.markdown)
        self.assertEqual(len(report.steps), 2)

    @patch("rag.embed", side_effect=embedding)
    def test_rejects_out_of_scope_tool_and_invalid_citations(self, _embed):
        with patch("rag._post", return_value=action("search", "apple", "keyword", "private.md")):
            with self.assertRaisesRegex(RuntimeError, "未選取"):
                agent.investigate(self.db, "apple", ["first.md"])
        with patch("rag._post", side_effect=[
            action("finish"),
            reply({"findings": [{"kind": "事實", "text": "claim", "citations": [99]}], "gaps": []}),
            reply({"findings": [{"kind": "事實", "text": "claim", "citations": [99]}], "gaps": []}),
        ]):
            with self.assertRaisesRegex(RuntimeError, "引用"):
                agent.investigate(self.db, "apple", ["first.md"])

    @patch("rag.embed", side_effect=embedding)
    def test_empty_report_is_retried_with_valid_evidence(self, _embed):
        with patch("rag._post", side_effect=[
            action("finish"),
            reply({"findings": [], "gaps": []}),
            reply({"findings": [{"kind": "事實", "text": "apple", "citations": [1]}], "gaps": []}),
        ]) as post:
            report = agent.investigate(self.db, "apple", ["first.md"])
        self.assertIn("apple", report.markdown)
        self.assertEqual(post.call_count, 3)

    @patch("rag.embed", side_effect=embedding)
    def test_history_requires_permission_and_cites_pinned_versions(self, _embed):
        sha = "a" * 40
        url = f"https://github.com/x/y/blob/{sha}/README.md"
        rag.index_document(self.db, "GitHub:x/y", "apple current", source_url=url)
        history = [{
            "sha": sha, "text": "apple previous version", "date": "2025-01-01",
            "message": "change", "source_url": url, "commit_url": f"https://github.com/x/y/commit/{sha}",
        }]
        history_action = action("history", "apple", "hybrid", "GitHub:x/y")
        with patch("github_readme.fetch_history", return_value=history) as fetch:
            with patch("rag._post", return_value=history_action):
                with self.assertRaisesRegex(RuntimeError, "未獲允許"):
                    agent.investigate(self.db, "apple", ["GitHub:x/y"])
            fetch.assert_not_called()
            with patch("rag._post", side_effect=[
                history_action,
                action("finish"),
                reply({"findings": [{"kind": "版本與演進", "text": "A commit changed the README", "citations": [2, 3]}], "gaps": []}),
            ]):
                report = agent.investigate(self.db, "apple", ["GitHub:x/y"], allow_history=True)
            fetch.assert_called_once_with(url)
        self.assertIn(f"/commit/{sha}", report.markdown)
        self.assertIn(f"/blob/{sha}/README.md#L1-L1", report.markdown)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 4)

    @patch("rag.embed", side_effect=embedding)
    def test_agent_tool_calls_are_bounded(self, _embed):
        responses = [action("search", f"apple {i}", "keyword") for i in range(agent.MAX_ACTIONS)]
        responses.append(reply({"findings": [{"kind": "事實", "text": "apple", "citations": [1]}], "gaps": []}))
        with patch("rag._post", side_effect=responses) as post:
            agent.investigate(self.db, "apple", ["first.md"])
        self.assertEqual(post.call_count, agent.MAX_ACTIONS + 1)

    @patch("rag.embed", side_effect=embedding)
    def test_repeated_search_is_skipped_and_initially_empty_search_requires_retry(self, _embed):
        responses = [
            action("search", "apple", "keyword"),
            action("search", "apple", "keyword"),
            action("finish"),
            reply({"findings": [{"kind": "事實", "text": "apple", "citations": [1]}], "gaps": []}),
        ]
        with patch("rag._post", side_effect=responses) as post:
            report = agent.investigate(self.db, "unmatched", ["first.md"])
        self.assertIn("重複搜尋", report.markdown)
        self.assertEqual(post.call_args_list[0].args[1]["format"]["properties"]["action"]["enum"], ["search"])


if __name__ == "__main__":
    unittest.main()
