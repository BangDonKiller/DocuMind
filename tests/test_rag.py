import io
import json
import re
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import rag


def fake_embed(texts, model=rag.EMBED_MODEL):
    return [[1.0, 0.0] if "apple" in text.lower() else [0.0, 1.0] for text in texts]


def make_pdf(encrypted=False):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    page = writer.add_blank_page(width=200, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
    })
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 10 100 Td (apple second page) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)
    if encrypted:
        writer.encrypt("secret")
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


class RagTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = rag.connect(Path(self.temp.name) / "index.sqlite3")
        self.addCleanup(self.db.close)

    @patch("rag.embed", side_effect=fake_embed)
    def test_update_delete_and_failed_update_preserve_index(self, embedding):
        self.assertTrue(rag.index_document(self.db, "doc.md", "apple first"))
        self.assertFalse(rag.index_document(self.db, "doc.md", "apple first"))
        self.assertEqual(embedding.call_count, 1)
        embedding.side_effect = RuntimeError("model unavailable")
        with self.assertRaises(RuntimeError):
            rag.index_document(self.db, "doc.md", "changed content")
        self.assertEqual(self.db.execute("SELECT text FROM chunks").fetchone()[0], "apple first")
        embedding.side_effect = fake_embed
        self.assertTrue(rag.index_document(self.db, "doc.md", "updated content"))
        self.assertEqual(self.db.execute("SELECT text FROM chunks").fetchall(), [("updated content",)])
        self.assertTrue(rag.delete_document(self.db, "doc.md"))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0], 0)

    @patch("rag.embed", side_effect=fake_embed)
    def test_model_mismatch_is_rejected(self, _embedding):
        rag.index_document(self.db, "a", "apple", "model-a")
        with self.assertRaises(ValueError):
            rag.index_document(self.db, "b", "other", "model-b")
        with self.assertRaises(ValueError):
            rag.search(self.db, "apple", "model-b")

    @patch("rag.embed", side_effect=fake_embed)
    def test_hybrid_search_includes_lexical_and_vector_results(self, _embedding):
        rag.index_document(self.db, "vector", "apple fruit")
        rag.index_document(self.db, "keyword", "needle")
        hits = rag.search(self.db, "apple needle")
        self.assertEqual({hit.name for hit in hits}, {"vector", "keyword"})
        self.assertGreater(next(h for h in hits if h.name == "vector").cosine, 0.9)
        self.assertGreater(next(h for h in hits if h.name == "keyword").keyword_overlap, 0)

    @patch("rag.embed", side_effect=fake_embed)
    def test_keyword_search_does_not_embed_or_return_nonmatches(self, embedding):
        rag.index_document(self.db, "first", "apple fruit")
        rag.index_document(self.db, "second", "needle")
        embedding.reset_mock()
        hits = rag.search(self.db, "needle", strategy="keyword")
        self.assertEqual([hit.name for hit in hits], ["second"])
        embedding.assert_not_called()
        self.assertEqual(rag.search(self.db, "missing", strategy="keyword"), [])
        with self.assertRaisesRegex(ValueError, "檢索方式"):
            rag.search(self.db, "needle", strategy="invalid")

    @patch("rag.embed", side_effect=fake_embed)
    def test_selected_document_limits_search_and_source_updates(self, embedding):
        rag.index_document(self.db, "first", "apple fruit", source_url="https://github.com/x/y/blob/old/README.md")
        rag.index_document(self.db, "second", "apple other")
        hits = rag.search(self.db, "apple", document="second")
        self.assertEqual([hit.name for hit in hits], ["second"])
        before = embedding.call_count
        self.assertFalse(rag.index_document(self.db, "first", "apple fruit", source_url="https://github.com/x/y/blob/new/README.md"))
        self.assertEqual(embedding.call_count, before)
        self.assertEqual(rag.source_url(self.db, "first"), "https://github.com/x/y/blob/new/README.md")

    @patch("rag.embed", side_effect=fake_embed)
    def test_multi_document_search_respects_selection_and_rejects_empty_selection(self, _embedding):
        for name in ("first", "second", "excluded"):
            rag.index_document(self.db, name, "apple " + name)
        hits = rag.search(self.db, "apple", document=["first", "second"])
        self.assertEqual({hit.name for hit in hits}, {"first", "second"})
        with self.assertRaisesRegex(ValueError, "至少選擇"):
            rag.search(self.db, "apple", document=[])

    @patch("rag.embed", side_effect=fake_embed)
    def test_multi_document_answer_uses_selected_sources(self, _embedding):
        for name in ("first", "second", "excluded"):
            rag.index_document(self.db, name, "apple " + name)
        hits, rewritten = rag.search_with_rewrite(self.db, "apple", ["first", "second"])
        self.assertIsNone(rewritten)
        with patch("rag._post", return_value={"message": {"content": json.dumps({
            "points": [{"text": "Combined answer", "citations": [1, 2]}]
        })}}) as post:
            answer, evidence = rag.answer("apple", hits)
        self.assertEqual(answer, "- Combined answer [1][2]")
        self.assertEqual({hit.name for hit in evidence}, {"first", "second"})
        context = post.call_args.args[1]["messages"][1]["content"]
        self.assertIn("first", context)
        self.assertIn("second", context)
        self.assertNotIn("excluded", context)

    @patch("rag.embed", side_effect=fake_embed)
    def test_multi_document_search_returns_more_than_four_relevant_sources(self, _embedding):
        names = [f"doc-{i}" for i in range(6)]
        for name in names:
            rag.index_document(self.db, name, "apple " + name)
        hits, rewritten = rag.search_with_rewrite(self.db, "apple", names)
        self.assertIsNone(rewritten)
        self.assertEqual({hit.name for hit in hits}, set(names))

    @patch("rag._post")
    @patch("rag.search")
    def test_multi_document_rewrite_preserves_scope(self, search, post):
        weak = rag.Hit("first", "other", 1, 1, 0.2, 0, 0.1)
        strong = rag.Hit("second", "installation", 1, 1, 0.8, 0, 0.1)
        search.side_effect = [[weak], [strong]]
        post.return_value = {"message": {"content": '{"query":"installation"}'}}
        hits, rewritten = rag.search_with_rewrite(self.db, "question", ["first", "second"])
        self.assertEqual(rewritten, "installation")
        self.assertEqual({hit.name for hit in hits}, {"first", "second"})
        for call in search.call_args_list:
            self.assertEqual(call.kwargs["document"], ["first", "second"])
            self.assertEqual(call.kwargs["limit"], 8)

    @patch("rag._post")
    @patch("rag.search")
    def test_query_rewrite_only_when_initial_results_are_weak(self, search, post):
        strong = rag.Hit("doc", "installation", 1, 2, 0.6, 0.0, 0.1)
        search.return_value = [strong]
        self.assertEqual(rag.search_with_rewrite(self.db, "question", "doc"), ([strong], None))
        post.assert_not_called()
        weak = rag.Hit("doc", "other", 3, 4, 0.2, 0.0, 0.1)
        search.side_effect = [[weak], [strong, weak]]
        post.return_value = {"message": {"content": '{"query":"installation"}'}}
        hits, rewritten = rag.search_with_rewrite(self.db, "question", "doc")
        self.assertEqual(rewritten, "installation")
        self.assertEqual({hit.text for hit in hits}, {"installation", "other"})
        self.assertEqual(search.call_args.kwargs["document"], "doc")
        self.assertEqual(search.call_args.args[1], "installation")

    @patch("rag._post", return_value={"message": {"content": "{}"}})
    @patch("rag.search")
    def test_invalid_query_rewrite_reports_error(self, search, _post):
        search.return_value = [rag.Hit("doc", "text", 1, 1, 0.2, 0, 0)]
        with self.assertRaisesRegex(RuntimeError, "改寫"):
            rag.search_with_rewrite(self.db, "question", "doc")

    @patch("rag.embed", side_effect=fake_embed)
    def test_summary_covers_document_and_preserves_citations_across_batches(self, _embedding):
        text = "\n".join(f"SECTION {i} " + ("apple " * 170) for i in range(10))
        rag.index_document(self.db, "long.md", text)
        total = self.db.execute("SELECT COUNT(*) FROM chunks WHERE document = 'long.md'").fetchone()[0]
        self.assertGreater(total, 4)
        calls = []

        def fake_post(_path, payload, timeout=180):
            content = payload["messages"][1]["content"]
            calls.append(content)
            ids = sorted({int(x) for x in re.findall(r"\[(\d+)\]", content)})
            return {"message": {"content": json.dumps({"points": [{"text": "Summary", "citations": ids}]})}}

        with patch("rag._post", side_effect=fake_post):
            summary, evidence = rag.summarize_document(self.db, "long.md")
        self.assertGreater(len(calls), 1)
        self.assertEqual(len(evidence), total)
        self.assertIn(f"[{total}]", summary)
        self.assertTrue(all(f"[{i}]" in "\n".join(calls) for i in range(1, total + 1)))

    def test_summary_retries_only_the_batch_with_invalid_citations(self):
        self.db.execute(
            "INSERT INTO documents (name, digest, model) VALUES (?, ?, ?)",
            ("long.md", "digest", rag.EMBED_MODEL),
        )
        self.db.executemany(
            "INSERT INTO chunks (document, text, start_line, end_line, embedding) VALUES (?, ?, ?, ?, ?)",
            [("long.md", f"source-{i}", i, i, "[1.0, 0.0]") for i in range(1, 26)],
        )
        calls = []

        def fake_post(_path, payload, timeout=180):
            content = payload["messages"][1]["content"]
            ids = sorted({int(x) for x in re.findall(r"\[(\d+)\]", content)})
            allowed = payload["format"]["properties"]["points"]["items"]["properties"]["citations"]["items"]["enum"]
            self.assertEqual(ids, allowed)
            calls.append(content)
            citations = [26] if "source-25" in content and calls.count(content) == 1 else ids
            return {"message": {"content": json.dumps({"points": [{"text": "Summary", "citations": citations}]})}}

        with patch("rag._post", side_effect=fake_post):
            summary, evidence = rag.summarize_document(self.db, "long.md")
        self.assertEqual(len(evidence), 25)
        self.assertIn("[25]", summary)
        self.assertNotIn("[26]", summary)
        self.assertEqual(sum("source-25" in call for call in calls), 2)
        self.assertEqual(sum("source-1\n" in call for call in calls), 1)

    @patch("rag.embed", side_effect=fake_embed)
    def test_summary_rejects_bad_citations_and_empty_document(self, _embedding):
        with self.assertRaises(ValueError):
            rag.summarize_document(self.db, "missing")
        rag.index_document(self.db, "first", "apple fruit")
        with patch("rag._post", return_value={"message": {"content": '{"points":[{"text":"Summary","citations":[999]}]}'}}) as post:
            with self.assertRaisesRegex(RuntimeError, "引用"):
                rag.summarize_document(self.db, "first")
            self.assertEqual(post.call_count, 2)
        with patch("rag._post", return_value={"message": {"content": '{"points":[{"text":"Summary","citations":[1]}]}'}, "done_reason": "length"}):
            with self.assertRaisesRegex(RuntimeError, "過長"):
                rag.summarize_document(self.db, "first")

    def test_chunk_positions_and_long_single_line(self):
        text = "first line\n" + "x" * 100 + "\nlast line"
        pieces = rag.chunks(text, max_chars=30, overlap=5)
        self.assertTrue(all(len(piece.text) <= 30 for piece in pieces))
        self.assertEqual((pieces[0].start, pieces[0].end), (1, 2))
        self.assertEqual(pieces[-1].end, 3)
        self.assertTrue(any(piece.start == 2 and piece.end == 2 for piece in pieces))

    @patch("rag._post")
    def test_refusal_and_citation_validation(self, post):
        weak = rag.Hit("a", "text", 1, 1, 0.1, 0.1, 0.0)
        self.assertEqual(rag.answer("question", [weak]), (rag.UNKNOWN, []))
        post.assert_not_called()
        strong = rag.Hit("a", "text", 1, 1, 0.8, 0.1, 0.0)
        post.return_value = {"message": {"content": '{"points":[]}'}}
        self.assertEqual(rag.answer("question", [strong]), (rag.UNKNOWN, []))
        post.return_value = {"message": {"content": '{"points":[{"text":"Answer","citations":[2]}]}'}}
        with self.assertRaisesRegex(RuntimeError, "引用"):
            rag.answer("question", [strong])
        post.return_value = {"message": {"content": '{"points":[{"text":"Answer","citations":[]}]}'}}
        with self.assertRaisesRegex(RuntimeError, "引用"):
            rag.answer("question", [strong])
        post.return_value = {"message": {"content": '{"points":[{"text":"Answer","citations":[1]}]}'}}
        self.assertEqual(rag.answer("question", [strong]), ("- Answer [1]", [strong]))
        borderline = rag.Hit("a", "text", 1, 1, 0.425, 0.33, 0.0)
        self.assertEqual(rag.answer("question", [borderline]), ("- Answer [1]", [borderline]))

    @patch("rag._post")
    def test_invalid_embedding_response_fails_explicitly(self, post):
        post.return_value = {"embeddings": [[0, 0]]}
        with self.assertRaises(RuntimeError):
            rag.embed(["text"])

    @patch("rag.embed", side_effect=fake_embed)
    def test_pdf_extract_index_update_and_page_citation(self, embedding):
        pages = rag.extract_pdf(make_pdf())
        self.assertEqual(pages, ["", "apple second page"])
        self.assertTrue(rag.index_pdf(self.db, "manual.pdf", pages))
        self.assertFalse(rag.index_pdf(self.db, "manual.pdf", pages))
        hit = rag.search(self.db, "apple")[0]
        self.assertEqual((hit.page, rag.location(hit)), (2, "第 2 頁"))
        with patch("rag._post", return_value={"message": {"content": '{"points":[{"text":"Answer","citations":[1]}]}'}}) as post:
            rag.answer("apple", [hit])
            self.assertIn("manual.pdf 第 2 頁", post.call_args.args[1]["messages"][1]["content"])
        embedding.side_effect = RuntimeError("model unavailable")
        with self.assertRaises(RuntimeError):
            rag.index_pdf(self.db, "manual.pdf", ["new content"])
        self.assertEqual(self.db.execute("SELECT text, page FROM chunks").fetchall(), [("apple second page", 2)])
        self.assertTrue(rag.delete_document(self.db, "manual.pdf"))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0], 0)

    def test_pdf_invalid_encrypted_and_no_text(self):
        with self.assertRaises(ValueError):
            rag.extract_pdf(b"not a PDF")
        with self.assertRaisesRegex(ValueError, "加密"):
            rag.extract_pdf(make_pdf(encrypted=True))
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        output = io.BytesIO()
        writer.write(output)
        with self.assertRaisesRegex(ValueError, "OCR"):
            rag.extract_pdf(output.getvalue())

    @patch("rag.embed", side_effect=fake_embed)
    def test_legacy_index_is_migrated_without_losing_text(self, _embedding):
        path = Path(self.temp.name) / "legacy.sqlite3"
        with closing(sqlite3.connect(path)) as old:
            old.executescript("""
                CREATE TABLE documents (name TEXT PRIMARY KEY, digest TEXT NOT NULL, model TEXT NOT NULL);
                CREATE TABLE chunks (id INTEGER PRIMARY KEY, document TEXT NOT NULL REFERENCES documents(name) ON DELETE CASCADE,
                    text TEXT NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, embedding TEXT NOT NULL);
                INSERT INTO documents VALUES ('old.md', 'digest', 'qwen3-embedding:0.6b');
                INSERT INTO chunks VALUES (1, 'old.md', 'apple', 3, 3, '[1.0, 0.0]');
            """)
        with closing(rag.connect(path)) as db:
            hit = rag.search(db, "apple")[0]
            self.assertIsNone(hit.page)
            self.assertEqual(rag.location(hit), "第 3–3 行")
            rag.index_pdf(db, "new.pdf", ["", "apple PDF"])
            self.assertEqual(set(rag.documents(db)), {"old.md", "new.pdf"})


if __name__ == "__main__":
    unittest.main()
