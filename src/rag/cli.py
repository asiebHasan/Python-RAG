"""CLI interface using Typer."""

from pathlib import Path

import typer
from rich.console import Console

app = typer.Typer(help="python-rag: Production-grade RAG system")
console = Console()


@app.command()
def ingest(path: Path = typer.Argument(..., help="Directory or file to ingest")) -> None:
    """Ingest documents into the RAG store."""
    console.print(f"[bold]Ingesting from:[/bold] {path}")
    # TODO: Implement ingest command


@app.command()
def query(question: str = typer.Argument(..., help="Question to ask")) -> None:
    """Query the RAG system."""
    console.print(f"[bold]Query:[/bold] {question}")
    # TODO: Implement query command


@app.command()
def evaluate(dataset: Path = typer.Argument(..., help="Eval dataset path")) -> None:
    """Run evaluation on a dataset."""
    console.print(f"[bold]Evaluating with:[/bold] {dataset}")
    # TODO: Implement evaluate command


if __name__ == "__main__":
    app()
