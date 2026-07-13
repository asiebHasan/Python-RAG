"""CLI interface using Typer."""

from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from rag.pipeline import RAGPipeline

app = typer.Typer(help="python-rag: Production-grade RAG system")
console = Console()


@app.command()
def ingest(  # noqa: B008
    path: Path = typer.Argument(..., help="Directory or file to ingest")
) -> None:
    """Ingest documents into the RAG store."""
    pipeline = RAGPipeline()

    if path.is_file():
        console.print(f"[bold]Ingesting file:[/bold] {path}")
        count = pipeline.ingest_file(path)
    elif path.is_dir():
        console.print(f"[bold]Ingesting directory:[/bold] {path}")
        count = pipeline.ingest_directory(path)
    else:
        console.print(f"[red]Error:[/red] {path} is not a valid file or directory")
        raise typer.Exit(1)

    console.print(f"[green]Success:[/green] Ingested {count} chunks")


@app.command()
def query(question: str = typer.Argument(..., help="Question to ask")) -> None:
    """Query the RAG system."""
    pipeline = RAGPipeline()

    console.print(f"[bold]Query:[/bold] {question}\n")

    with console.status("[bold cyan]Thinking...[/bold cyan]"):
        result = pipeline.query(question)

    console.print(Markdown(result.answer))

    if result.sources:
        console.print("\n[bold]Sources:[/bold]")
        table = Table(show_header=True, header_style="bold")
        table.add_column("#")
        table.add_column("Source")
        table.add_column("Score")

        for i, source in enumerate(result.sources, 1):
            source_name = source.chunk.metadata.get("source", "unknown")
            table.add_row(str(i), source_name, f"{source.score:.3f}")

        console.print(table)

    console.print(f"\n[dim]Model: {result.model} | Tokens: {result.tokens_used}[/dim]")


@app.command()
def evaluate(  # noqa: B008
    dataset: Path = typer.Argument(..., help="Eval dataset path (JSON)")
) -> None:
    """Run evaluation on a dataset."""
    import json

    if not dataset.exists():
        console.print(f"[red]Error:[/red] Dataset not found: {dataset}")
        raise typer.Exit(1)

    with open(dataset, encoding="utf-8") as f:
        data = json.load(f)

    console.print(f"[bold]Running evaluation on {len(data)} queries...[/bold]\n")

    pipeline = RAGPipeline()
    from rag.evaluator import Evaluator

    evaluator = Evaluator()
    report = evaluator.run_eval(data, pipeline)

    # Display results
    table = Table(title="Evaluation Results", show_header=True, header_style="bold")
    table.add_column("Metric")
    table.add_column("Value")

    for metric, value in report.avg_metrics.items():
        table.add_row(metric, f"{value:.3f}")

    console.print(table)
    console.print(f"\n[dim]Total queries: {report.total_queries}[/dim]")


@app.command()
def version() -> None:
    """Show version information."""
    from rag import __version__

    console.print(f"[bold]python-rag[/bold] v{__version__}")


if __name__ == "__main__":
    app()
