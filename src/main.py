"""Main CLI application for lyrics-notes analysis."""

import typer
from pathlib import Path
from typing import Optional
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from .pipeline import LyricsNotePipeline
from .vocal_separators import DemucsVocalSeparator
from .pitch_detectors import BasicPitchDetector, LibrosaDetector

app = typer.Typer(
    name="lyrics-notes",
    help="Extract vocals and analyze notes with lyrics mapping",
    rich_markup_mode="rich"
)
console = Console()


@app.command()
def analyze(
    audio_file: Path = typer.Argument(..., help="Path to audio file to analyze"),
    lyrics_file: Optional[Path] = typer.Option(None, "--lyrics", "-l", help="Path to lyrics text file"),
    output_dir: Optional[Path] = typer.Option(None, "--output", "-o", help="Output directory"),
    vocal_separator: str = typer.Option("demucs", "--vocal-sep", help="Vocal separator: demucs"),
    pitch_detector: str = typer.Option("basic-pitch", "--pitch-det", help="Pitch detector: basic-pitch, librosa"),
    device: str = typer.Option("auto", "--device", help="Device for processing: auto, cpu, cuda"),
    save_vocals: bool = typer.Option(True, "--save-vocals/--no-save-vocals", help="Save separated vocals"),
):
    """
    Analyze audio file to extract vocals and detect notes with optional lyrics mapping.
    
    [bold green]Example usage:[/bold green]
    
    [dim]# Basic analysis[/dim]
    lyrics-notes analyze song.mp3
    
    [dim]# With lyrics file[/dim]  
    lyrics-notes analyze song.mp3 --lyrics lyrics.txt
    
    [dim]# Custom output directory[/dim]
    lyrics-notes analyze song.mp3 --output ./results
    """
    if not audio_file.exists():
        console.print(f"❌ Audio file not found: {audio_file}", style="red")
        raise typer.Exit(1)
    
    # Load lyrics if provided
    lyrics_text = None
    if lyrics_file:
        if not lyrics_file.exists():
            console.print(f"❌ Lyrics file not found: {lyrics_file}", style="red")
            raise typer.Exit(1)
        
        with open(lyrics_file, 'r', encoding='utf-8') as f:
            lyrics_text = f.read()
        console.print(f"📖 Loaded lyrics from: {lyrics_file}")
    
    # Setup components
    try:
        if vocal_separator == "demucs":
            sep = DemucsVocalSeparator(device=device)
        else:
            console.print(f"❌ Unknown vocal separator: {vocal_separator}", style="red")
            raise typer.Exit(1)
        
        if pitch_detector == "basic-pitch":
            try:
                det = BasicPitchDetector(use_gpu=True)  # Enable GPU for GTX 1080 TI
            except ImportError as e:
                console.print(f"❌ Basic Pitch не доступен: {e}", style="red")
                console.print("💡 Переключаюсь на LibrosaDetector...", style="yellow")
                det = LibrosaDetector()
        elif pitch_detector == "librosa":
            det = LibrosaDetector()
        else:
            console.print(f"❌ Unknown pitch detector: {pitch_detector}", style="red")
            raise typer.Exit(1)
        
        # Create pipeline
        pipeline = LyricsNotePipeline(
            vocal_separator=sep,
            pitch_detector=det,
            output_dir=output_dir
        )
        
        # Run analysis
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Processing audio...", total=None)
            
            result = pipeline.analyze_audio(
                audio_file,
                lyrics_text=lyrics_text,
                save_vocals=save_vocals
            )
        
        # Display results
        console.print("\n✅ [bold green]Analysis complete![/bold green]")
        console.print(f"🎼 Detected {len(result.notes)} notes")
        if result.mapped_notes:
            console.print(f"🔗 Mapped {len(result.mapped_notes)} notes to lyrics")
        
        if result.vocal_audio_path:
            console.print(f"🎤 Vocals saved to: [cyan]{result.vocal_audio_path}[/cyan]")
        
        notes_file = pipeline.output_dir / f"{audio_file.stem}_notes.txt"
        console.print(f"📄 Results saved to: [cyan]{notes_file}[/cyan]")
        
    except Exception as e:
        console.print(f"❌ Error during analysis: {e}", style="red")
        raise typer.Exit(1)


@app.command()
def info():
    """Show information about available components."""
    console.print("[bold]Available Components:[/bold]")
    console.print("\n[bold cyan]Vocal Separators:[/bold cyan]")
    console.print("• demucs - HT Demucs fine-tuned v4")
    
    console.print("\n[bold cyan]Pitch Detectors:[/bold cyan]")  
    console.print("• basic-pitch - Spotify's Basic Pitch (GPU accelerated)")
    console.print("• librosa - Librosa PipTrack pitch detection")
    
    console.print("\n[bold cyan]Usage Example:[/bold cyan]")
    console.print("lyrics-notes analyze song.mp3 --lyrics lyrics.txt")


if __name__ == "__main__":
    app()