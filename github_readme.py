"""Fetch a public repository's README at a fixed commit."""

import base64
import binascii
import json
import re
from urllib.parse import quote, urlsplit

import requests

MAX_RESPONSE_BYTES = 2_000_000


def _github_json(url: str, params: dict[str, str] | None = None) -> dict:
    try:
        with requests.get(
            url,
            params=params,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "rag-readme-assistant"},
            timeout=(10, 30),
            allow_redirects=False,
            stream=True,
        ) as response:
            if response.status_code != 200:
                raise RuntimeError(
                    f"GitHub API 回傳 HTTP {response.status_code}；請確認儲存庫為公開且未超過 API 用量限制。"
                )
            data = bytearray()
            for block in response.iter_content(chunk_size=65536):
                data.extend(block)
                if len(data) > MAX_RESPONSE_BYTES:
                    raise ValueError("GitHub 回應過大，無法匯入。")
            result = json.loads(data)
    except (requests.RequestException, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"無法讀取 GitHub：{exc}") from exc
    if not isinstance(result, dict):
        raise RuntimeError("GitHub 回傳了無效資料。")
    return result


def fetch_readme(repo_url: str) -> tuple[str, str, str]:
    url = urlsplit(repo_url.strip())
    if (
        url.scheme != "https"
        or url.netloc.lower() != "github.com"
        or url.query
        or url.fragment
    ):
        raise ValueError("請輸入 https://github.com/擁有者/儲存庫 的網址。")
    parts = url.path.strip("/").split("/")
    if len(parts) != 2 or not all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in parts):
        raise ValueError("請輸入儲存庫首頁網址，而不是檔案、分支或其他網址。")
    owner, repo = parts
    if repo.endswith(".git"):
        repo = repo[:-4]
    if owner in (".", "..") or repo in ("", ".", ".."):
        raise ValueError("儲存庫名稱無效。")
    api = f"https://api.github.com/repos/{quote(owner, safe='')}/{quote(repo, safe='')}"
    branch = _github_json(api).get("default_branch")
    if not isinstance(branch, str) or not branch:
        raise RuntimeError("GitHub 未回傳預設分支。")
    ref = _github_json(f"{api}/git/ref/heads/{quote(branch, safe='/')}").get("object")
    commit = ref.get("sha") if isinstance(ref, dict) else None
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise RuntimeError("GitHub 未回傳有效的版本資訊。")
    result = _github_json(f"{api}/readme", {"ref": commit})
    path = result.get("path")
    encoded = result.get("content")
    if (
        result.get("encoding") != "base64"
        or not isinstance(path, str)
        or not path
        or any(part in ("", ".", "..") for part in path.split("/"))
        or not isinstance(encoded, str)
    ):
        raise RuntimeError("GitHub 未回傳可讀取的 README 內容。")
    try:
        text = base64.b64decode(re.sub(r"\s+", "", encoded), validate=True).decode("utf-8-sig")
    except (binascii.Error, UnicodeDecodeError) as exc:
        raise ValueError("README 不是有效的 UTF-8 文字。") from exc
    source = f"https://github.com/{quote(owner, safe='')}/{quote(repo, safe='')}/blob/{commit}/{quote(path, safe='/')}"
    return f"GitHub:{owner.lower()}/{repo.lower()}", text, source
