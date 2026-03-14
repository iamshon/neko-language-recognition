"""NekoDB command-line interface."""

from __future__ import annotations

import sys

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table

console = Console()


@click.group()
@click.version_option(package_name="nekodb")
def main():
    """NekoDB: A local-first cat vocalization learning toolkit."""
    pass


@main.command()
def setup():
    """Download required models (~400MB, one-time)."""
    from nekodb.setup import is_setup_complete, setup_all

    if is_setup_complete():
        console.print("[green]Models already downloaded. Setup complete.[/green]")
        return

    console.print("Downloading AVES encoder model...")
    console.print("This is a one-time download (~400MB).\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        console=console,
    ) as progress:
        task = progress.add_task("Downloading AVES...", total=100)

        def on_progress(downloaded: int, total: int):
            pct = (downloaded / total) * 100 if total > 0 else 0
            progress.update(task, completed=pct)

        setup_all(progress_callback=on_progress)

    console.print("\n[green]Setup complete![/green]")
    console.print("All models are stored locally. No network needed from here on.")


@main.command()
@click.argument("name")
@click.option("--breed", default=None, help="Cat breed")
@click.option("--birth", default=None, help="Birth date (YYYY-MM-DD)")
def init(name: str, breed: str | None, birth: str | None):
    """Register a new cat."""
    from nekodb.cat import Cat

    cat = Cat(name, breed=breed, birth_date=birth)
    console.print(f"\n[green]Cat '{name}' registered![/green]")
    console.print(f"Data directory: {cat.data_dir}")
    console.print(f"\nNext: run [bold]nekodb listen[/bold] to start recording.")
    cat.close()


@main.command()
@click.option("--duration", default=None, help="Recording duration (e.g., '1h', '30m')")
@click.option("--device", default=None, type=int, help="Audio device index")
@click.option("--cat", "cat_name", default=None, help="Cat name (uses most recent if omitted)")
def listen(duration: str | None, device: int | None, cat_name: str | None):
    """Start listening for cat vocalizations."""
    from nekodb.setup import is_setup_complete

    if not is_setup_complete():
        console.print("[red]Models not downloaded. Run 'nekodb setup' first.[/red]")
        sys.exit(1)

    # TODO (Week 2): implement full listener pipeline
    console.print("[yellow]Listener not yet implemented. Coming in Week 2.[/yellow]")
    console.print("This will include:")
    console.print("  - Real-time audio capture via sounddevice")
    console.print("  - Cat-VAD (energy gate + AVES classifier)")
    console.print("  - Automatic feature extraction and storage")


@main.command()
@click.argument("segment_id", required=False, type=int)
@click.option("--last", default=None, help="Show meows from last N hours (e.g., '24h')")
@click.option("--cat", "cat_name", default=None, help="Cat name")
def show(segment_id: int | None, last: str | None, cat_name: str | None):
    """Show recorded meows."""
    cat_name = cat_name or _find_default_cat()
    if not cat_name:
        console.print("[red]No cat registered. Run 'nekodb init <name>' first.[/red]")
        return

    from nekodb.cat import Cat

    with Cat(cat_name) as cat:
        stats = cat.stats()
        if stats["total_meows"] == 0:
            console.print(f"No meows recorded for {cat.name} yet.")
            console.print(f"Run [bold]nekodb listen[/bold] to start recording.")
            return

        table = Table(title=f"{cat.name}'s Vocal Stats")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Total meows", str(stats["total_meows"]))
        table.add_row("Labeled", str(stats["labeled_meows"]))
        for label, count in stats["label_counts"].items():
            table.add_row(f"  {label}", str(count))
        console.print(table)


@main.command()
@click.argument("segment_id", type=int)
@click.option("--top", "top_k", default=10, help="Number of results")
@click.option("--cat", "cat_name", default=None, help="Cat name")
def similar(segment_id: int, top_k: int, cat_name: str | None):
    """Find meows similar to a given meow."""
    cat_name = cat_name or _find_default_cat()
    if not cat_name:
        console.print("[red]No cat registered.[/red]")
        return

    from nekodb.cat import Cat

    with Cat(cat_name) as cat:
        results = cat.find_similar(segment_id, top_k=top_k)
        if not results:
            console.print("No similar meows found.")
            return

        table = Table(title=f"Meows similar to #{segment_id}")
        table.add_column("ID", style="cyan")
        table.add_column("Similarity", style="green")

        for r in results:
            table.add_row(str(r["id"]), f"{r['similarity']:.3f}")
        console.print(table)


@main.command()
@click.argument("segment_ids", nargs=-1, type=int, required=True)
@click.argument("label", type=str)
@click.option("--cat", "cat_name", default=None, help="Cat name")
def tag(segment_ids: tuple[int, ...], label: str, cat_name: str | None):
    """Label meow(s) with a tag."""
    cat_name = cat_name or _find_default_cat()
    if not cat_name:
        console.print("[red]No cat registered.[/red]")
        return

    # TODO (Week 4): integrate with LabelRegistry
    console.print(f"[yellow]Tagging not yet implemented. Coming in Week 4.[/yellow]")
    console.print(f"Will tag segment(s) {segment_ids} as '{label}'")


@main.command()
@click.option("--cat", "cat_name", default=None, help="Cat name")
def stats(cat_name: str | None):
    """Show summary statistics."""
    cat_name = cat_name or _find_default_cat()
    if not cat_name:
        console.print("[red]No cat registered.[/red]")
        return

    from nekodb.cat import Cat

    with Cat(cat_name) as cat:
        s = cat.stats()
        console.print(f"\n[bold]{cat.name}[/bold]")
        console.print(f"  Total meows: {s['total_meows']}")
        console.print(f"  Labeled: {s['labeled_meows']}")
        if s["label_counts"]:
            console.print("  Labels:")
            for label, count in s["label_counts"].items():
                console.print(f"    {label}: {count}")


@main.command()
@click.option("--cat", "cat_name", default=None, help="Cat name")
def predict(cat_name: str | None):
    """Live prediction mode."""
    # TODO (Week 4)
    console.print("[yellow]Prediction not yet implemented. Coming in Week 4.[/yellow]")


@main.command()
@click.option("--cat", "cat_name", default=None, help="Cat name")
def tags(cat_name: str | None):
    """Show all labels and their counts."""
    cat_name = cat_name or _find_default_cat()
    if not cat_name:
        console.print("[red]No cat registered.[/red]")
        return

    from nekodb.cat import Cat

    with Cat(cat_name) as cat:
        label_counts = cat.stats()["label_counts"]
        if not label_counts:
            console.print("No labels yet. Use [bold]nekodb tag <id> <label>[/bold] to add one.")
            return

        table = Table(title="Labels")
        table.add_column("Label", style="cyan")
        table.add_column("Count", style="green")
        for label, count in label_counts.items():
            table.add_row(label, str(count))
        console.print(table)


def _find_default_cat() -> str | None:
    """Find the most recently used cat name."""
    from nekodb.config import CATS_DIR

    if not CATS_DIR.exists():
        return None

    cats = sorted(CATS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    for cat_dir in cats:
        if cat_dir.is_dir() and (cat_dir / "nekodb.sqlite3").exists():
            return cat_dir.name
    return None


if __name__ == "__main__":
    main()
