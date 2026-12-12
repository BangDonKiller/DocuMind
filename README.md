# 本機文件 RAG 與 Agent 助手

匯入公開 GitHub README 或本機文件，使用 Ollama 在本機產生摘要、回答問題與分析報告，並附上原文引用。內建的 Acme SDK 是虛構範例。

![文件問答與 Agent 分析介面](docs/images/multi-document.png)

## 功能

- **文件管理**：支援公開 GitHub README、UTF-8 的 Markdown／文字檔，以及文字型 PDF。
- **文件摘要**：分批整理單份文件，保留行號或頁碼引用。
- **文件問答**：對一份或多份文件進行混合檢索與快速問答；證據不足時拒答。
- **Agent 分析**：多步搜尋、比較文件、提出推論與可能的知識缺口，並下載 Markdown 報告。跨文件引用不足時會重試；仍無法修正的結論會被排除或標示為無法確認。
- **版本探索**：可授權 Agent 查詢公開 GitHub README 的歷史版本。

## 系統架構

![文件索引、RAG 問答與 Agent 調查流程](docs/architecture.svg)

## 安裝與啟動

需要 Python 3.10+、[Ollama](https://ollama.com/) 和足夠的記憶體與磁碟空間。以下為 Windows PowerShell 指令：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b
ollama pull qwen3:8b
.\.venv\Scripts\python.exe -m streamlit run app.py
```

確保 Ollama 已啟動並監聽 `127.0.0.1:11434`。模型名稱設定於 `rag.py`；更換嵌入模型後，須刪除所有已匯入文件並重新建立索引。

## 使用方式

1. 在側邊欄匯入文件，或載入示範文件；選擇單一文件可產生摘要。
2. 在問答區選擇文件，或勾選「搜尋所有已匯入文件」。一般問答適合快速查詢；Agent 適合跨文件比較與產生報告。
3. Agent 分析恰好兩份文件時，「第一篇／第二篇」依選取順序解讀；全選時依名稱排序。超過兩份時，請以名稱或主題指明所需文件。
4. 檢查回答下方的引用與檢索結果。GitHub 引用可連到匯入版本的原文；Agent 報告可下載為 Markdown。
5. 重新匯入相同來源可更新文件；刪除文件會一併刪除其索引。移除問答選項只會縮小檢索範圍，不會刪除文件。

## 測試與評估

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe evaluate.py
```

評估腳本使用少量範例統計檢索與拒答結果；加上 `--retrieval-only` 可跳過生成。統計數字不是回答正確率，仍需人工核對回答與引用。

## 限制與注意事項

- **來源與大小**：GitHub 匯入僅支援公開儲存庫預設分支的 README。PDF 上限 20 MB，擷取文字上限 100,000 字元；不支援 OCR 或加密 PDF。
- **檢索範圍**：SQLite 索引位於 `data\index.sqlite3`，每次檢索會掃描所選文件的片段，適合少量文件。全選不代表模型會完整閱讀每份文件。
- **回答品質**：檢索門檻與有限的 Agent 步數可能漏掉相關內容；弱相關候選、推論、知識缺口與引用都需人工核對。引用格式正確不等於事實正確。
- **版本與分析**：授權後，Agent 最多讀取匯入版本及之前的三個同路徑 GitHub README 版本，不追蹤改名；本機文件更新不保留舊版。Agent 不執行任意 Python 或自動分析資料集。
- **隱私與效能**：匯入 GitHub 會連線 GitHub API；嵌入與回答使用本機 Ollama。Agent 需要多次模型呼叫，通常比一般問答慢；處理敏感文件前，仍須確認模型與部署環境可信。
