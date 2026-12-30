"""Unit tests for the CSV Q&A CLI module."""

import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from python_project.csv_qa import (
    CsvQAError,
    answer_csv_question,
    load_csv_context,
)


class CsvQATests(unittest.TestCase):
    def test_load_csv_context_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "sales.csv"
            csv_file.write_text("product,price,qty\nApple,10,2\nBanana,5,4\n", encoding="utf-8")

            context = load_csv_context(csv_file)
            self.assertIn("File: sales.csv", context)
            self.assertIn("Columns (3): product, price, qty", context)
            self.assertIn("Total data rows: 2", context)
            self.assertIn("Apple, 10, 2", context)

    def test_load_csv_context_missing_file(self) -> None:
        with self.assertRaises(CsvQAError):
            load_csv_context("non_existent_file.csv")

    def test_load_csv_context_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = Path(tmpdir) / "empty.csv"
            csv_file.write_text("", encoding="utf-8")
            with self.assertRaises(CsvQAError):
                load_csv_context(csv_file)

    def test_answer_csv_question_with_mock_client(self) -> None:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text="Total rows: 2."
        )

        reply = answer_csv_question(
            "How many rows?",
            "File: sales.csv\nTotal data rows: 2",
            client=mock_client,
        )
        self.assertEqual(reply, "Total rows: 2.")
        mock_client.models.generate_content.assert_called_once()

    def test_answer_csv_question_requires_api_key(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(CsvQAError):
                answer_csv_question("Summarize", "File: sales.csv")


if __name__ == "__main__":
    unittest.main()
