import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import rag
import agent


class AppTests(unittest.TestCase):
    def test_select_all_documents_without_losing_manual_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.sqlite3"
            connect = rag.connect
            with closing(connect(path)) as db:
                db.executemany(
                    "INSERT INTO documents (name, digest, model) VALUES (?, ?, ?)",
                    [(f"doc-{i:03}.md", str(i), rag.EMBED_MODEL) for i in range(100)],
                )
                db.commit()
            report = agent.Report("# report", [], [])
            with (
                patch("rag.connect", side_effect=lambda: connect(path)),
                patch("agent.investigate", return_value=report) as investigate,
            ):
                app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py")).run(timeout=20)
                app.multiselect[0].set_value(["doc-001.md", "doc-002.md"]).run(timeout=20)
                next(box for box in app.checkbox if box.label == "搜尋所有已匯入文件").check().run(timeout=20)
                next(field for field in app.text_input if field.label == "分析問題").set_value("test")
                next(button for button in app.button if button.label == "開始 Agent 分析").click().run(timeout=20)
                self.assertFalse(app.exception)
                self.assertEqual(len(investigate.call_args.args[2]), 100)
                next(box for box in app.checkbox if box.label == "搜尋所有已匯入文件").uncheck().run(timeout=20)
                self.assertEqual(app.multiselect[0].value, ["doc-001.md", "doc-002.md"])

    def test_agent_report_is_downloadable_and_preserves_existing_question_flow(self):
        report = agent.Report("# 文件分析報告\n\n資料不足。", [], ["搜尋"])
        with tempfile.TemporaryDirectory() as directory:
            connect = rag.connect
            with patch("rag.embed", return_value=[[1.0, 0.0]]):
                with closing(connect(Path(directory) / "index.sqlite3")) as db:
                    rag.index_document(db, "doc.md", "apple")
            with (
                patch("rag.connect", side_effect=lambda: connect(Path(directory) / "index.sqlite3")),
                patch("agent.investigate", return_value=report) as investigate,
            ):
                app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py")).run(timeout=20)
                next(field for field in app.text_input if field.label == "分析問題").set_value("test")
                next(button for button in app.button if button.label == "開始 Agent 分析").click().run(timeout=20)
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertTrue(any("文件分析報告" in item.value for item in app.markdown))
                self.assertEqual(investigate.call_args.args[1:], ("test", ["doc.md"]))
                self.assertFalse(investigate.call_args.kwargs["allow_history"])
                self.assertEqual(len(app.get("download_button")), 1)

    def test_multi_document_selection_and_deletion(self):
        response = {"message": {"content": json.dumps({
            "points": [{"text": "Combined answer", "citations": [1, 2]}]
        })}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.sqlite3"
            connect = rag.connect
            with patch("rag.embed", side_effect=lambda texts, model=rag.EMBED_MODEL: [[1.0, 0.0] for _ in texts]):
                with closing(connect(path)) as db:
                    for name in ("first", "second", "excluded"):
                        rag.index_document(db, name, "apple " + name)
                with (
                    patch("rag.connect", side_effect=lambda: connect(path)),
                    patch("rag._post", return_value=response) as post,
                ):
                    app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py")).run(timeout=20)
                    app.multiselect[0].set_value(["first", "second"])
                    next(field for field in app.text_input if field.label == "想了解什麼？").set_value("apple")
                    next(button for button in app.button if button.label == "查詢").click().run(timeout=20)
                    self.assertFalse(app.exception)
                    self.assertFalse(app.error)
                    self.assertTrue(any("Combined answer [1][2]" in item.value for item in app.markdown))
                    self.assertEqual(
                        {item.label.split(" · ")[0] for item in app.expander if item.label.startswith("[")},
                        {"[1] first", "[2] second"},
                    )
                    context = post.call_args.args[1]["messages"][1]["content"]
                    self.assertNotIn("excluded", context)
                    app.selectbox[0].set_value("first").run(timeout=20)
                    next(button for button in app.button if button.label == "刪除所選文件").click().run(timeout=20)
                    self.assertFalse(app.exception)
                    self.assertEqual(app.multiselect[0].value, ["second"])
                    with closing(connect(path)) as db:
                        self.assertEqual(set(rag.documents(db)), {"second", "excluded"})
                    app.multiselect[0].set_value([]).run(timeout=20)
                    self.assertTrue(next(button for button in app.button if button.label == "查詢").disabled)
                    with closing(connect(path)) as db:
                        self.assertEqual(set(rag.documents(db)), {"second", "excluded"})
                    for name in ("second", "excluded"):
                        app.selectbox[0].set_value(name).run(timeout=20)
                        next(button for button in app.button if button.label == "刪除所選文件").click().run(timeout=20)
                        self.assertFalse(app.exception)
                    self.assertTrue(next(button for button in app.button if button.label == "查詢").disabled)
                    with patch("github_readme.fetch_readme", return_value=(
                        "GitHub:test/repo", "apple document", "https://github.com/test/repo/blob/abc/README.md"
                    )):
                        next(field for field in app.text_input if field.label == "公開 GitHub 儲存庫網址").set_value(
                            "https://github.com/test/repo"
                        )
                        next(button for button in app.button if button.label == "匯入 GitHub README").click().run(timeout=20)
                    self.assertFalse(app.exception)
                    self.assertEqual(app.multiselect[0].value, ["GitHub:test/repo"])

    def test_import_summary_and_questions_keep_the_selected_document(self):
        response = {
            "message": {"content": json.dumps({"points": [{"text": "Test answer", "citations": [1]}]})}
        }
        with tempfile.TemporaryDirectory() as directory:
            connect = rag.connect
            with (
                patch("rag.connect", side_effect=lambda: connect(Path(directory) / "index.sqlite3")),
                patch("rag.embed", side_effect=lambda texts, model=rag.EMBED_MODEL: [[1.0, 0.0] for _ in texts]),
                patch(
                    "github_readme.fetch_readme",
                    return_value=("GitHub:test/repo", "Test document", "https://github.com/test/repo/blob/abc/README.md"),
                ),
                patch("rag._post", return_value=response),
            ):
                app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py")).run(timeout=20)
                self.assertFalse(app.exception)
                next(field for field in app.text_input if field.label == "公開 GitHub 儲存庫網址").set_value(
                    "https://github.com/test/repo"
                )
                next(button for button in app.button if button.label == "匯入 GitHub README").click().run(timeout=20)
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertEqual(app.selectbox[0].value, "GitHub:test/repo")

                next(button for button in app.button if button.label == "產生重點摘要").click().run(timeout=20)
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertTrue(any("Test answer [1]" in item.value for item in app.markdown))
                self.assertTrue(any("[1] GitHub:test/repo" in item.label for item in app.expander))

                next(field for field in app.text_input if field.label == "想了解什麼？").set_value("test")
                next(button for button in app.button if button.label == "查詢").click().run(timeout=20)
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertTrue(any("Test answer [1]" in item.value for item in app.markdown))
                self.assertTrue(any("[1] GitHub:test/repo" in item.label for item in app.expander))

    def test_local_file_import_remains_available_in_sidebar(self):
        uploaded = SimpleNamespace(name="notes.txt", getvalue=lambda: b"Local document")
        with tempfile.TemporaryDirectory() as directory:
            connect = rag.connect
            with (
                patch("rag.connect", side_effect=lambda: connect(Path(directory) / "index.sqlite3")),
                patch("rag.embed", side_effect=lambda texts, model=rag.EMBED_MODEL: [[1.0, 0.0] for _ in texts]),
                patch("streamlit.file_uploader", return_value=uploaded),
            ):
                app = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py")).run(timeout=20)
                self.assertTrue(any(item.label == "匯入本機文件或載入範例" for item in app.expander))
                next(button for button in app.button if button.label == "匯入 / 更新").click().run(timeout=20)
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertEqual(app.selectbox[0].value, "notes.txt")


if __name__ == "__main__":
    unittest.main()
