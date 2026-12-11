import re
from contextlib import closing
from pathlib import Path

import streamlit as st

import agent
import github_readme
import rag

st.set_page_config(page_title="GitHub README 助手", page_icon="📄", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"] {
        max-width: 1000px;
        padding-top: 3rem;
        padding-bottom: 5rem;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid #dedfd8;
    }
    .workspace-label {
        color: #64736a;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        margin-bottom: 0.4rem;
        text-transform: uppercase;
    }
    .section-label {
        color: #587263;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        margin-bottom: -0.5rem;
    }
    @media (max-width: 640px) {
        [data-testid="stMainBlockContainer"] {
            padding-top: 1.5rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def show_sources(db, response, evidence, *, show_scores=False):
    cited = {int(number) for number in re.findall(r"\[(\d+)\]", response)}
    if not cited:
        return
    st.subheader("引用來源")
    for i, hit in enumerate(evidence, 1):
        if i not in cited:
            continue
        with st.expander(f"[{i}] {hit.name} · {rag.location(hit)}"):
            st.text(hit.text)
            url = rag.source_url(db, hit.name)
            if url and hit.page is None:
                st.link_button("在 GitHub 查看原文", f"{url}#L{hit.start}-L{hit.end}")
            if show_scores:
                st.caption(f"向量相似度 {hit.cosine:.3f}；關鍵字覆蓋率 {hit.keyword_overlap:.2f}")


with closing(rag.connect()) as db:
    with st.sidebar:
        st.markdown('<div class="workspace-label">README WORKSPACE</div>', unsafe_allow_html=True)
        st.header("文件管理")
        st.caption("匯入來源，選擇要閱讀的文件。")
        repo_url = st.text_input("公開 GitHub 儲存庫網址", placeholder="https://github.com/owner/repo")
        if st.button("匯入 GitHub README"):
            try:
                with st.spinner("正在下載並建立索引…"):
                    name, text, url = github_readme.fetch_readme(repo_url)
                    changed = rag.index_document(db, name, text, source_url=url)
                st.session_state["selected_document"] = name
                if "question_documents" in st.session_state and name not in st.session_state["question_documents"]:
                    st.session_state["question_documents"].append(name)
                st.success("README 已匯入。" if changed else "README 內容未變更，已更新來源版本。")
            except (ValueError, RuntimeError) as exc:
                st.error(f"匯入失敗：{exc}")

        with st.expander("匯入本機文件或載入範例"):
            st.caption("支援 UTF-8 的 .md、.txt 與可擷取文字的 .pdf；同名文件會更新。")
            uploaded = st.file_uploader("選擇文件", type=["md", "txt", "pdf"])
            if st.button("匯入 / 更新", disabled=uploaded is None):
                try:
                    if uploaded is None:
                        raise ValueError("請先選擇文件。")
                    if Path(uploaded.name).suffix.lower() == ".pdf":
                        pages = rag.extract_pdf(uploaded.getvalue())
                        changed = rag.index_pdf(db, uploaded.name, pages)
                        empty_pages = [str(i) for i, page in enumerate(pages, 1) if not page.strip()]
                        if empty_pages:
                            st.warning(f"以下頁面沒有可擷取文字，未納入索引：{', '.join(empty_pages)}。掃描頁面需先進行 OCR。")
                    else:
                        text = uploaded.getvalue().decode("utf-8-sig")
                        changed = rag.index_document(db, uploaded.name, text)
                    st.session_state["selected_document"] = uploaded.name.strip()
                    if "question_documents" in st.session_state and uploaded.name.strip() not in st.session_state["question_documents"]:
                        st.session_state["question_documents"].append(uploaded.name.strip())
                    st.success("索引已更新。" if changed else "內容未變更，保留現有索引。")
                except (UnicodeDecodeError, ValueError, RuntimeError) as exc:
                    st.error(f"匯入失敗：{exc}")

            if st.button("載入示範文件"):
                try:
                    for path in sorted(Path("examples").glob("*.md")):
                        rag.index_document(db, path.name, path.read_text(encoding="utf-8"))
                    st.success("示範文件已載入。")
                except (OSError, ValueError, RuntimeError) as exc:
                    st.error(f"載入失敗：{exc}")

        st.divider()
        names = rag.documents(db)
        selected = None
        if names:
            selected = st.selectbox("選擇摘要或刪除的文件", names, key="selected_document")
            if st.button("刪除所選文件"):
                rag.delete_document(db, selected)
                if "question_documents" in st.session_state:
                    st.session_state["question_documents"] = [
                        name for name in st.session_state["question_documents"] if name != selected
                    ]
                st.rerun()
        else:
            st.info("尚未匯入文件。")

    st.markdown('<div class="workspace-label">DOCUMENT READER</div>', unsafe_allow_html=True)
    st.title("GitHub README 助手")
    st.caption("先掌握重點，再深入細節。每個回答都能回到原文。")
    if selected:
        st.caption(f"目前閱讀：{selected}")
    else:
        st.info("從左側匯入 GitHub README，或選擇本機文件開始。")

    with st.container(border=True):
        st.markdown('<div class="section-label">01 / OVERVIEW</div>', unsafe_allow_html=True)
        st.subheader("整理文件重點")
        st.caption("閱讀整份文件並整理重點。較長的文件需要多一些時間。")
        if st.button("產生重點摘要", disabled=selected is None, type="primary"):
            try:
                if selected is None:
                    raise ValueError("請先匯入並選擇文件。")
                with st.spinner("正在分批整理文件，請稍候…"):
                    response, evidence = rag.summarize_document(db, selected)
                st.subheader("重點摘要")
                st.write(response)
                show_sources(db, response, evidence)
            except (ValueError, RuntimeError) as exc:
                st.error(f"摘要失敗：{exc}")

    with st.container(border=True):
        st.markdown('<div class="section-label">02 / QUESTIONS</div>', unsafe_allow_html=True)
        st.subheader("文件問答")
        st.caption("快速檢索並回答；下方 Agent 則可多步搜尋、推論和產生報告。兩者共用此處的文件範圍。")
        all_documents = st.checkbox("搜尋所有已匯入文件", disabled=not names)
        if names:
            selected_documents = st.multiselect(
                "選擇問答文件", names,
                default=[selected] if "question_documents" not in st.session_state and selected else None,
                key="question_documents", disabled=all_documents,
            )
            question_documents = names if all_documents else selected_documents
        else:
            question_documents = []
        st.caption("選取恰好兩份文件時，「第一篇／第二篇」依選取順序解讀；全選時依名稱排序。超過兩份時請用名稱或主題指明。移除選項不會刪除文件。")
        question = st.text_input("想了解什麼？", placeholder="例如：如何安裝與使用這個專案？")
        if st.button("查詢", disabled=not question_documents):
            try:
                if not question_documents:
                    raise ValueError("請至少選擇一份文件。")
                with st.spinner("正在檢索並生成回答…"):
                    hits, rewritten = rag.search_with_rewrite(db, question, question_documents)
                    response, evidence = rag.answer(question, hits)
                st.subheader("回答")
                st.write(response)
                show_sources(db, response, evidence, show_scores=True)
                with st.expander("檢視檢索結果"):
                    if rewritten:
                        st.caption(f"原問題未達門檻，已改用英文關鍵字重新檢索：{rewritten}")
                    if not hits:
                        st.write("沒有文件片段。")
                    for hit in hits:
                        st.write(f"{hit.name}：{rag.location(hit)}")
                        st.caption(f"融合分數 {hit.score:.4f} · 向量相似度 {hit.cosine:.3f} · 關鍵字覆蓋率 {hit.keyword_overlap:.2f}")
                        st.text(hit.text)
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))

    with st.container(border=True):
        st.markdown('<div class="section-label">03 / AGENT RESEARCH</div>', unsafe_allow_html=True)
        st.subheader("Agent 文件分析報告")
        st.caption("使用上方選取的問答文件。Agent 可多次檢索、比較證據並指出可能的知識缺口；報告需人工核對。")
        agent_question = st.text_input("分析問題", placeholder="例如：這些文件有哪些共同概念與差異？")
        allow_history = st.checkbox(
            "允許 Agent 連線 GitHub 查詢所選 README 的歷史版本",
            help="僅查詢公開儲存庫、匯入版本以前最多三個 README 版本；不會執行模型產生的程式碼。",
        )
        if st.button("開始 Agent 分析", disabled=not question_documents):
            st.session_state.pop("agent_report", None)
            try:
                with st.spinner("Agent 正在調查文件並產生報告，可能需要數次模型呼叫…"):
                    report = agent.investigate(db, agent_question, question_documents, allow_history=allow_history)
                st.session_state["agent_report"] = report
            except (ValueError, RuntimeError) as exc:
                st.error(f"Agent 分析失敗：{exc}")

        report = st.session_state.get("agent_report")
        if report is not None:
            st.markdown(report.markdown)
            st.download_button("下載 Markdown 報告", report.markdown, file_name="agent-report.md", mime="text/markdown")
            with st.expander("檢視本次調查的證據"):
                if not report.evidence:
                    st.write("沒有可供分析的候選片段。")
                for i, item in enumerate(report.evidence, 1):
                    st.write(f"[{i}] {item.name} · {item.location}")
                    if item.cosine is not None and item.keyword_overlap is not None:
                        strength = "弱相關候選，需核對" if item.weak else "候選片段，需核對"
                        st.caption(f"{strength} · 向量相似度 {item.cosine:.3f} · 關鍵字覆蓋率 {item.keyword_overlap:.2f}")
                    st.text(item.text)
