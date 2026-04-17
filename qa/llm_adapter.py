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
    timeout_sec: int = 180,
) -> str:
    timeout_sec = int(os.getenv("OLLAMA_TIMEOUT_SEC", str(timeout_sec)))
    num_predict = int(os.getenv("OLLAMA_NUM_PREDICT", "192"))
    num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "2048"))

    url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
    endpoint = f"{url}/api/chat"

    system_prompt = (
        "あなたはベイズ推定教材のアシスタントです。"
        "与えられたコンテキスト（docs/実行ログ/コード変更）に基づき、"
        "根拠のない断定を避け、分からない場合は不足情報を明示してください。"
        "回答は簡潔に8行以内で返してください。"
    )
    user_content = _build_user_content(query, context)

    payload = {
        "model": model,
        "stream": False,
        "options": {
            "num_predict": num_predict,
            "num_ctx": num_ctx,
            "temperature": 0.2,
        },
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
    except error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8")
        except Exception:
            detail = ""
        detail_lower = detail.lower()
        if exc.code >= 500 and (
            "runner has unexpectedly stopped" in detail_lower
            or "runner process has terminated" in detail_lower
        ):
            raise RuntimeError(
                "Ollama runner stopped unexpectedly during generation. "
                "This is commonly caused by resource limits in Codespaces. "
                "Try a smaller model (e.g. qwen2.5:0.5b) and lower OLLAMA_NUM_CTX/OLLAMA_NUM_PREDICT."
            ) from exc
        raise RuntimeError(f"Ollama API error (HTTP {exc.code}). {detail[:200]}") from exc
    except TimeoutError as exc:
        raise RuntimeError(
            f"Ollama request timed out after {timeout_sec}s. "
            "Try a smaller model (e.g. qwen2.5:0.5b) or set OLLAMA_TIMEOUT_SEC higher."
        ) from exc
    except error.URLError as exc:
        err_text = str(exc).lower()
        if "timed out" in err_text:
            raise RuntimeError(
                f"Ollama request timed out after {timeout_sec}s. "
                "Try a smaller model (e.g. qwen2.5:0.5b) or set OLLAMA_TIMEOUT_SEC higher."
            ) from exc
        if "eof" in err_text or "connection reset" in err_text or "broken pipe" in err_text:
            raise RuntimeError(
                "Ollama runner stopped unexpectedly during generation. "
                "This is commonly caused by resource limits in Codespaces. "
                "Try a smaller model (e.g. qwen2.5:0.5b) and lower OLLAMA_NUM_CTX/OLLAMA_NUM_PREDICT."
            ) from exc
        raise RuntimeError(
            "Ollama server is not reachable. Start Ollama and ensure /api/chat is available."
        ) from exc

    parsed = json.loads(body)
    message = parsed.get("message", {})
    text = (message.get("content") or "").strip()
    if not text:
        return "回答を生成できませんでした。"
    return text
