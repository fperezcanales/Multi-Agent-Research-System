"""Punto de entrada de la CLI."""

import typer

app = typer.Typer(help="Multi-Agent Research System")


@app.callback()
def main() -> None:
    """Multi-Agent Research System."""


if __name__ == "__main__":
    app()
