"""Flask web application for the calculator."""

from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from python_project.calculator import (
    CalculationError,
    evaluate_expression,
    format_result,
)


def create_app() -> Flask:
    """Create and configure the Flask calculator application."""
    app = Flask(__name__)

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.post("/api/calculate")
    def calculate():
        payload = request.get_json(silent=True) or {}
        expression = payload.get("expression", "")
        try:
            value = evaluate_expression(expression)
            return jsonify({"result": format_result(value)})
        except CalculationError as exc:
            return jsonify({"error": str(exc)}), 400

    return app


app = create_app()
