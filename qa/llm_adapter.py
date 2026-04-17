from __future__ import annotations

import json
import os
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
