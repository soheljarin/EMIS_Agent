"""Question-answering CLI for inspecting and querying local CSV files with Gemini."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
from typing import Any

from google import genai
from google.genai import types

DEFAULT_MODEL = "gemini-3.5-flash-lite"
_MAX_CSV_CHARS = 120_000


class CsvQAError(RuntimeError):
    """Raised when loading a CSV file or generating an answer fails."""


def load_csv_context(csv_path: str | Path, *, max_chars: int = _MAX_CSV_CHARS) -> str:
    """Load a CSV file and format its headers, row count, and rows for prompting."""
    path = Path(csv_path)
    if not path.is_file():
        raise CsvQAError(f"CSV file not found: {path}")

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = list(csv.reader(fh))
    except OSError as exc:
        raise CsvQAError(f"Failed to read CSV file {path}: {exc}") from exc
    except csv.Error as exc:
        raise CsvQAError(f"Invalid CSV format in {path}: {exc}") from exc

    if not reader:
        raise CsvQAError(f"CSV file is empty: {path}")

    headers = reader[0]
    rows = reader[1:]
    summary = (
        f"File: {path.name}\n"
        f"Columns ({len(headers)}): {', '.join(headers)}\n"
        f"Total data rows: {len(rows)}\n\n"
    )

    lines = [", ".join(headers)]
    for row in rows:
        lines.append(", ".join(row))

    body = "\n".join(lines)
    if len(summary) + len(body) > max_chars:
        allowed = max(0, max_chars - len(summary) - 64)
        body = body[:allowed] + "\n... [truncated due to size limit]"

    return summary + body


def answer_csv_question(
    question: str,
    csv_context: str,
    *,
    model: str = DEFAULT_MODEL,
    language: str = "auto",
    client: Any | None = None,
) -> str:
    """Answer a question strictly based on the loaded CSV data."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise CsvQAError("Question cannot be empty.")

    if client is None:
        if not os.environ.get("GEMINI_API_KEY"):
            raise CsvQAError(
                "GEMINI_API_KEY environment variable is not set. "
                "Set it before running: set GEMINI_API_KEY=your-api-key"
            )
        client = genai.Client()

    language_rule = (
        "Respond in the same language as the user's question."
        if language == "auto"
        else f"Always respond in {language}."
    )

    system_instruction = (
        "You are a precise data analyst assistant. Answer the user's question "
        f"using ONLY the provided CSV data. {language_rule} "
        "If the answer cannot be determined from the CSV, say so."
    )

    prompt = (
        f"CSV Data:\n\"\"\"\n{csv_context}\n\"\"\"\n\n"
        f"Question: {cleaned_question}"
    )

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
            ),
        )
    except Exception as exc:
        raise CsvQAError(f"Failed to generate answer: {exc}") from exc

    return (response.text or "").strip()


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def run_cli(argv: list[str] | None = None) -> None:
    """Run the CSV Q&A CLI in one-shot or interactive mode."""
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Ask questions about a local CSV file using Gemini."
    )
    parser.add_argument("csv_file", help="Path to the CSV file.")
    parser.add_argument(
        "question",
        nargs="?",
        help="Optional single question. Omit to start interactive mode.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", DEFAULT_MODEL),
        help=f"Gemini model to use (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--lang",
        default="auto",
        help="Response language (e.g. 'en' or 'English', default: 'auto').",
    )
    args = parser.parse_args(argv)

    try:
        csv_context = load_csv_context(args.csv_file)
    except CsvQAError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    if args.question:
        try:
            print(
                answer_csv_question(
                    args.question, csv_context, model=args.model, language=args.lang
                )
            )
        except CsvQAError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        return

    print(f"Loaded {args.csv_file}. Ask a question (type 'exit' or 'quit' to stop).")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        try:
            reply = answer_csv_question(
                question, csv_context, model=args.model, language=args.lang
            )
            print(f"\nAnswer:\n{reply}")
        except CsvQAError as exc:
            print(f"Error: {exc}", file=sys.stderr)


if __name__ == "__main__":
    run_cli()
