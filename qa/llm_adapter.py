from __future__ import annotations

import json
import os
from urllib import error, request
from typing import Any


def _build_user_content(query: str, context: dict[str, Any]) -> str:
    payload = {
        "query": query,
        "docs": context.get("docs", []),
        "execution": context.get("execution"),
        "code_changes": context.get("code_changes", {}),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def ask_openai(
    query: str,
    context: dict[str, Any],
    model: str = "gpt-4o-mini",
    api_key: str | None = None,
) -> str:
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    try:
        from openai import OpenAI
    except Exception as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError("openai package is not installed") from exc

    client = OpenAI(api_key=key)

    system_prompt = (
        "あなたはベイズ推定教材のアシスタントです。"
        "与えられたコンテクスト（docs/実行ログ/コード変更）に基づき、"
        "根拠のない断定を避け、分からない場合は不足情報を明示してください。"
    )
    user_content = _build_user_content(query, context)

    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    )

    text = getattr(response, "output_text", "")
    if not text:
        return "回答を生成できませんでした。"
    return text.strip()


def ask_ollama(
    query: str,
    context: dict[str, Any],
    model: str = "llama3.2:3b",
    base_url: str | None = None,
    timeout_sec: int = 60,
) -> str:
    url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
    endpoint = f"{url}/api/chat"

    system_prompt = (
        "あなたはベイズ推定教材のアシスタントです。"
        "与えられたコンテキスト（docs/実行ログ/コード変更）に基づき、"
        "根拠のない断定を避け、分からない場合は不足情報を明示してください。"
    )
    user_content = _build_user_content(query, context)

    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }

    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        endpoint,
        method="POST",
        data=data,
        headers={"Content-Type": "application/json"},
    )

    try:
        with request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read().decode("utf-8")
    except error.URLError as exc:
        raise RuntimeError(
            "Ollama server is not reachable. Start Ollama and ensure /api/chat is available."
        ) from exc

    parsed = json.loads(body)
    message = parsed.get("message", {})
    text = (message.get("content") or "").strip()
    if not text:
        return "回答を生成できませんでした。"
    return text
