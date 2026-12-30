"""Unit and integration tests for the web calculator."""

import unittest

from python_project.app import create_app
from python_project.calculator import (
    CalculationError,
    evaluate_expression,
    format_result,
)


class CalculatorEvaluatorTests(unittest.TestCase):
    def test_basic_operations_and_precedence(self) -> None:
        self.assertEqual(evaluate_expression("2 + 3 * 4"), 14)
        self.assertEqual(evaluate_expression("(2 + 3) * 4"), 20)
        self.assertEqual(evaluate_expression("10 - 3 - 2"), 5)
        self.assertEqual(evaluate_expression("15 / 4"), 3.75)
        self.assertEqual(evaluate_expression("17 % 5"), 2)
        self.assertEqual(evaluate_expression("2 ** 5"), 32)
        self.assertEqual(evaluate_expression("2 ^ 5"), 32)
        self.assertEqual(evaluate_expression("-5 + +8"), 3)

    def test_unicode_operators(self) -> None:
        self.assertEqual(evaluate_expression("6 × 7 ÷ 2 − 1"), 20)

    def test_format_result(self) -> None:
        self.assertEqual(format_result(8 / 2), "4")
        self.assertEqual(format_result(0.1 + 0.2), "0.3")
        self.assertEqual(format_result(42), "42")

    def test_error_cases(self) -> None:
        invalid_cases = [
            "",
            "   ",
            "1 / 0",
            "5 % 0",
            "2 +",
            "2 ** 5000",
            "0 ** -1",
            "__import__('os')",
            "True + 1",
        ]
        for expr in invalid_cases:
            with self.subTest(expr=expr):
                with self.assertRaises(CalculationError):
                    evaluate_expression(expr)


class CalculatorAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = create_app().test_client()

    def test_index_page(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Calculator", response.data)

    def test_calculate_endpoint_success(self) -> None:
        response = self.client.post("/api/calculate", json={"expression": "(10 + 5) * 2"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"result": "30"})

    def test_calculate_endpoint_error(self) -> None:
        response = self.client.post("/api/calculate", json={"expression": "10 / 0"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())


if __name__ == "__main__":
    unittest.main()
