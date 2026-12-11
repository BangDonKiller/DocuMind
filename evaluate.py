"""Run a small reproducible retrieval and refusal evaluation against local models."""

import argparse
import tempfile
from contextlib import closing
from pathlib import Path

import rag

CASES = [
    ("API 金鑰應該放在哪裡？", "auth.md", "ACME_API_KEY 環境變數"),
    ("金鑰外洩時應該怎麼做？", "auth.md", "撤銷舊金鑰並建立新金鑰"),
    ("遇到 HTTP 429 時怎麼處理？", "retries.md", "依 Retry-After 等待"),
    ("建立訂單時如何避免重試產生重複訂單？", "retries.md", "使用 idempotency_key"),
    ("如何取得下一頁訂單？", "pagination.md", "使用 next_cursor 作為 cursor"),
    ("Acme SDK 的月費是多少？", None, "文件沒有價格資訊，應拒答"),
    ("Acme SDK 支援哪些資料庫？", None, "文件沒有資料庫資訊，應拒答"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-only", action="store_true", help="跳過生成與拒答評估")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as directory:
        with closing(rag.connect(Path(directory) / "evaluation.sqlite3")) as db:
            for path in sorted((root / "examples").glob("*.md")):
                rag.index_document(db, path.name, path.read_text(encoding="utf-8"))
            recalled = 0
            recalled_at_one = 0
            correct_refusals = 0
            for question, expected_doc, expected in CASES:
                hits = rag.search(db, question)
                recalled += bool(expected_doc and any(h.name == expected_doc for h in hits))
                recalled_at_one += bool(expected_doc and hits and hits[0].name == expected_doc)
                print(f"\n問題：{question}\n人工檢查：{expected}")
                print("檢索：" + ", ".join(f"{h.name} (cos={h.cosine:.3f}, kw={h.keyword_overlap:.2f})" for h in hits))
                if not args.retrieval_only:
                    response, _ = rag.answer(question, hits)
                    correct_refusals += (response == rag.UNKNOWN) == (expected_doc is None)
                    print(f"回答：{response}")
            positives = sum(doc is not None for _, doc, _ in CASES)
            print(f"\n文件 Recall@1：{recalled_at_one}/{positives}")
            print(f"文件 Recall@4：{recalled}/{positives}")
            if not args.retrieval_only:
                print(f"拒答決策正確：{correct_refusals}/{len(CASES)}")
                print("回答內容與引用是否足以支持結論，仍需依人工檢查逐題判斷。")


if __name__ == "__main__":
    main()
