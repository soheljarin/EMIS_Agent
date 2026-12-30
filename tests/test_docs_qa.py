"""Unit tests for the Google Gen AI documentation Q&A program."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.error import URLError

from python_project.docs_qa import (
    DocsQAError,
    answer_question,
    extract_text_from_html,
    fetch_documentation,
)


class DocsQATests(unittest.TestCase):
    def test_extract_text_from_html_ignores_scripts_and_styles(self) -> None:
        html = """
        <html>
          <head><style>.hidden { display: none; }</style></head>
          <body>
            <script>console.log("ignore me");</script>
            <h1>Google Gen AI SDK</h1>
            <p>Use genai.Client() to get started.</p>
          </body>
        </html>
        """
        text = extract_text_from_html(html)
        self.assertIn("Google Gen AI SDK", text)
        self.assertIn("Use genai.Client() to get started.", text)
        self.assertNotIn("console.log", text)
        self.assertNotIn("display: none", text)

    def test_fetch_documentation_success(self) -> None:
        mock_response = MagicMock()
        mock_response.headers.get_content_charset.return_value = "utf-8"
        mock_response.read.return_value = b"<html><body><p>SDK Docs</p></body></html>"
        mock_response.__enter__.return_value = mock_response

        with patch("python_project.docs_qa.urlopen", return_value=mock_response):
            text = fetch_documentation("https://example.com/docs")

        self.assertEqual(text, "SDK Docs")

    def test_fetch_documentation_network_error(self) -> None:
        with patch("python_project.docs_qa.urlopen", side_effect=URLError("offline")):
            with self.assertRaises(DocsQAError):
                fetch_documentation("https://example.com/docs")

    def test_answer_question_with_mock_client(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="Use genai.Client()."
        )

        result = answer_question(
            "How do I initialize the client?",
            "Initialize with genai.Client().",
            client=mock_client,
        )

        self.assertEqual(result, "Use genai.Client().")
        mock_client.models.generate_content.assert_called_once()

    def test_answer_question_wraps_client_errors(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = RuntimeError("API error")

        with self.assertRaises(DocsQAError):
            answer_question("What is this?", "Some docs", client=mock_client)

    def test_answer_question_requires_non_empty_question(self) -> None:
        with self.assertRaises(DocsQAError):
            answer_question("   ", "Some docs", client=MagicMock())

    def test_answer_question_requires_api_key_when_no_client(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(DocsQAError):
                answer_question("What is this?", "Some docs")


if __name__ == "__main__":
    unittest.main()
