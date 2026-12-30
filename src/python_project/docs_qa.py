"""Question-answering CLI grounded in the Google Gen AI Python SDK documentation."""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
import os
import re
import sys
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from google import genai
from google.genai import types

DOCS_URL = "https://googleapis.github.io/python-genai/"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
_MAX_DOC_CHARS = 120_000


class DocsQAError(RuntimeError):
    """Raised when fetching documentation or generating an answer fails."""


class _TextExtractor(HTMLParser):
    """Extract visible text from HTML while ignoring script/style blocks."""

    _IGNORED_TAGS = {"script", "style", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self._ignore_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._IGNORED_TAGS:
            self._ignore_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._IGNORED_TAGS and self._ignore_depth > 0:
            self._ignore_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._ignore_depth == 0:
            text = data.strip()
            if text:
                self._chunks.append(text)

    def get_text(self) -> str:
        joined = "\n".join(self._chunks)
        return re.sub(r"\n{3,}", "\n\n", joined).strip()


def extract_text_from_html(html: str) -> str:
    """Convert raw HTML into clean, readable plain text."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.get_text()


def fetch_documentation(url: str = DOCS_URL, timeout: float = 15.0) -> str:
    """Download and extract text from the Google Gen AI SDK documentation."""
    request = Request(url, headers={"User-Agent": "python-genai-docs-qa/1.0"})
    try:
        with urlopen(request, timeout=timeout) as response:
            charset = response.headers.get_content_charset() or "utf-8"
            html = response.read().decode(charset, errors="replace")
    except URLError as exc:
        raise DocsQAError(f"Failed to fetch documentation from {url}: {exc}") from exc

    text = extract_text_from_html(html)
    if not text:
        raise DocsQAError(f"No readable text found at {url}.")
    return text[:_MAX_DOC_CHARS]


def answer_question(
    question: str,
    documentation: str,
    *,
    model: str = DEFAULT_MODEL,
    language: str = "auto",
    client: Any | None = None,
) -> str:
    """Answer a user question strictly using the provided documentation."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise DocsQAError("Question cannot be empty.")

    if client is None:
        if not os.environ.get("GEMINI_API_KEY"):
            raise DocsQAError(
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
        "You are a helpful documentation assistant for the Google Gen AI Python SDK "
        "(https://googleapis.github.io/python-genai/). Answer the user's question using "
        f"ONLY the provided documentation text. {language_rule} "
        "If the answer is not in the documentation, clearly say so."
    )

    prompt = (
        f"Documentation ({DOCS_URL}):\n"
        f"\"\"\"\n{documentation}\n\"\"\"\n\n"
        f"Question: {cleaned_question}"
    )

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
            ),
        )
    except Exception as exc:
        raise DocsQAError(f"Failed to generate answer: {exc}") from exc

    return (response.text or "").strip()


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def run_cli(argv: list[str] | None = None) -> None:
    """Run the documentation Q&A CLI in one-shot or interactive mode."""
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Ask questions based on the Google Gen AI Python SDK docs."
    )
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
        "--url",
        default=DOCS_URL,
        help="Documentation URL to load.",
    )
    parser.add_argument(
        "--lang",
        default="auto",
        help="Response language (e.g. 'en' or 'English', default: 'auto').",
    )
    args = parser.parse_args(argv)

    try:
        print(f"Loading documentation from {args.url}...")
        docs = fetch_documentation(args.url)
    except DocsQAError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    if args.question:
        try:
            print(
                answer_question(
                    args.question, docs, model=args.model, language=args.lang
                )
            )
        except DocsQAError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
        return

    print("Ready! Ask a question (type 'exit' or 'quit' to stop).")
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
            reply = answer_question(
                question, docs, model=args.model, language=args.lang
            )
            print(f"\nAnswer:\n{reply}")
        except DocsQAError as exc:
            print(f"Error: {exc}", file=sys.stderr)


if __name__ == "__main__":
    run_cli()
