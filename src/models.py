"""Data models for the lyrics-notes system."""

from dataclasses import dataclass
from typing import List, Optional
from pathlib import Path

from .interfaces.pitch_detector import Note


@dataclass
class LyricsSegment:
    """Represents a segment of lyrics with timing."""
    text: str
    start_time: float  # seconds
    end_time: float    # seconds
    
    @property
    def duration(self) -> float:
        """Get segment duration in seconds."""
        return self.end_time - self.start_time


@dataclass
class NoteWithLyrics:
    """Represents a note mapped to lyrics."""
    note: Note
    lyrics_segment: Optional[LyricsSegment]
    lyrics_text: str  # The specific text portion for this note
    
    @property
    def start_time(self) -> float:
        return self.note.start_time
    
    @property
    def end_time(self) -> float:
        return self.note.end_time
    
    @property
    def pitch(self) -> float:
        return self.note.pitch
    
    @property
    def note_name(self) -> str:
        return self.note.note_name


@dataclass
class AnalysisResult:
    """Complete analysis result."""
    audio_file: Path
    vocal_audio_path: Optional[Path]
    notes: List[Note]
    lyrics_segments: List[LyricsSegment]
    mapped_notes: List[NoteWithLyrics]
    
    def save_notes_to_file(self, output_path: Path) -> None:
        """Save note analysis to text file."""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(f"Analysis Results for: {self.audio_file.name}\n")
            f.write("=" * 50 + "\n\n")
            
            if self.mapped_notes:
                f.write("Notes with Lyrics:\n")
                f.write("-" * 20 + "\n")
                for note_with_lyrics in self.mapped_notes:
                    f.write(f"Time: {note_with_lyrics.start_time:.2f}s - {note_with_lyrics.end_time:.2f}s\n")
                    f.write(f"Note: {note_with_lyrics.note_name} (MIDI: {note_with_lyrics.pitch:.1f})\n")
                    f.write(f"Text: {note_with_lyrics.lyrics_text}\n")
                    f.write(f"Confidence: {note_with_lyrics.note.confidence:.2f}\n")
                    f.write("\n")
            else:
                f.write("Raw Notes (no lyrics mapping):\n")
                f.write("-" * 30 + "\n")
                for note in self.notes:
                    f.write(f"Time: {note.start_time:.2f}s - {note.end_time:.2f}s\n")
                    f.write(f"Note: {note.note_name} (MIDI: {note.pitch:.1f})\n")
                    f.write(f"Confidence: {note.confidence:.2f}\n")
                    f.write("\n")