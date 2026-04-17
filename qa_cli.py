from __future__ import annotations

import argparse
from pathlib import Path

from qa.execution_logger import run_script_and_capture
from qa.orchestrator import QAOrchestrator


def _print_response(answer: str, sources: list[str]) -> None:
    print(answer)
    if sources:
        print("\nSources:")
        for src in sources:
            print(f"- {src}")


def cmd_run(args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    payload = run_script_and_capture(root, args.script)
    print(f"execution_id: {payload['execution_id']}")
    print(f"script: {payload['script']}")
    print(f"return_code: {payload['return_code']}")
    print(f"log: {payload['path']}")
    if payload.get("stdout"):
        print("\nstdout:")
        print(payload["stdout"])
    if payload.get("stderr"):
        print("\nstderr:")
        print(payload["stderr"])
    return int(payload["return_code"])


def cmd_ask(args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    qa = QAOrchestrator(root)
    resp = qa.ask(args.query, backend=args.backend, model=args.model)
    _print_response(resp.answer, resp.sources)
    return 0


def cmd_run_and_ask(args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    payload = run_script_and_capture(root, args.script)
    qa = QAOrchestrator(root)
    resp = qa.ask(args.query, backend=args.backend, model=args.model)

    print(f"[ran] {payload['script']} (code={payload['return_code']})")
    print(f"[log] {payload['path']}\n")
    _print_response(resp.answer, resp.sources)

    return int(payload["return_code"])


def cmd_repl(args: argparse.Namespace) -> int:
    root = Path(__file__).resolve().parent
    qa = QAOrchestrator(root)

    print("Q&A REPL. Type 'exit' to quit.")
    while True:
        q = input("Q> ").strip()
        if q.lower() in {"exit", "quit"}:
            return 0
        if not q:
            continue
        resp = qa.ask(q, backend=args.backend, model=args.model)
        _print_response(resp.answer, resp.sources)
        print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Grounded Q&A CLI")
    sub = parser.add_subparsers(required=True)

    p_run = sub.add_parser("run", help="Run script and capture logs")
    p_run.add_argument("script", help="Script path (e.g., run_demo.py)")
    p_run.set_defaults(func=cmd_run)

    p_ask = sub.add_parser("ask", help="Ask a grounded question")
    p_ask.add_argument("query", help="Question text")
    p_ask.add_argument(
        "--backend",
        choices=["kb", "openai", "ollama"],
        default="kb",
        help="Answer backend",
    )
    p_ask.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name")
    p_ask.set_defaults(func=cmd_ask)

    p_ra = sub.add_parser("run-and-ask", help="Run a script and then ask")
    p_ra.add_argument("script", help="Script path")
    p_ra.add_argument("query", help="Question text")
    p_ra.add_argument(
        "--backend",
        choices=["kb", "openai", "ollama"],
        default="kb",
        help="Answer backend",
    )
    p_ra.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name")
    p_ra.set_defaults(func=cmd_run_and_ask)

    p_repl = sub.add_parser("repl", help="Interactive Q&A loop")
    p_repl.add_argument(
        "--backend",
        choices=["kb", "openai", "ollama"],
        default="kb",
        help="Answer backend",
    )
    p_repl.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name")
    p_repl.set_defaults(func=cmd_repl)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
