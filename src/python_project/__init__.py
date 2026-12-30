"""Entry point for the web calculator application."""

from python_project.app import app


def main() -> None:
    """Run the Flask development server."""
    app.run(host="127.0.0.1", port=5000, debug=True)
