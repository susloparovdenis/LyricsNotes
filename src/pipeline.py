"""Main pipeline for vocal analysis and note-lyrics mapping."""

import librosa
import soundfile as sf
from pathlib import Path
from typing import List, Optional, Union
import re

from .interfaces.vocal_separator import VocalSeparator
from .interfaces.pitch_detector import PitchDetector
from .models import LyricsSegment, NoteWithLyrics, AnalysisResult
from .vocal_separators import DemucsVocalSeparator
from .pitch_detectors import BasicPitchDetector, LibrosaDetector


class LyricsNotePipeline:
    """Main pipeline for processing audio and mapping notes to lyrics."""
    
    def __init__(self,
                 vocal_separator: Optional[VocalSeparator] = None,
                 pitch_detector: Optional[PitchDetector] = None,
                 output_dir: Optional[Path] = None):
        """
        Initialize the pipeline.
        
        Args:
            vocal_separator: Vocal separation implementation
            pitch_detector: Pitch detection implementation  
            output_dir: Directory for output files
        """
        self.vocal_separator = vocal_separator or DemucsVocalSeparator()
        if pitch_detector is None:
            try:
                self.pitch_detector = BasicPitchDetector(use_gpu=True)
            except ImportError:
                print("⚠️  Basic Pitch недоступен, используется LibrosaDetector")
                self.pitch_detector = LibrosaDetector()
        else:
            self.pitch_detector = pitch_detector
        self.output_dir = Path(output_dir) if output_dir else Path("output")
        self.output_dir.mkdir(exist_ok=True)
        
    def analyze_audio(self, 
                     audio_path: Union[str, Path],
                     lyrics_text: Optional[str] = None,
                     save_vocals: bool = True) -> AnalysisResult:
        """
        Analyze audio file and extract notes with optional lyrics mapping.
        
        Args:
            audio_path: Path to input audio file
            lyrics_text: Optional lyrics text for mapping
            save_vocals: Whether to save separated vocals to file
            
        Returns:
            Complete analysis result
        """
        audio_path = Path(audio_path)
        print(f"🎵 Analyzing: {audio_path.name}")
        print(f"🔧 Using vocal separator: {self.vocal_separator.name}")
        print(f"🎼 Using pitch detector: {self.pitch_detector.name}")
        
        # Step 1: Separate vocals
        print("🎤 Separating vocals...")
        vocal_audio = self.vocal_separator.separate_vocals(audio_path)
        sample_rate = self.vocal_separator.get_sample_rate()
        
        # Save vocals if requested
        vocal_audio_path = None
        if save_vocals:
            vocal_audio_path = self.output_dir / f"{audio_path.stem}_vocals.wav"
            sf.write(vocal_audio_path, vocal_audio, sample_rate)
            print(f"💾 Saved vocals to: {vocal_audio_path}")
        
        # Step 2: Detect notes
        print("🎼 Detecting notes...")
        notes = self.pitch_detector.detect_notes(vocal_audio, sample_rate)
        print(f"📝 Found {len(notes)} notes")
        
        # Step 3: Parse lyrics (if provided)
        lyrics_segments = []
        if lyrics_text:
            print("📖 Processing lyrics...")
            lyrics_segments = self._parse_lyrics(lyrics_text)
            print(f"📝 Found {len(lyrics_segments)} lyrics segments")
        
        # Step 4: Map notes to lyrics
        mapped_notes = []
        if lyrics_segments:
            print("🔗 Mapping notes to lyrics...")
            mapped_notes = self._map_notes_to_lyrics(notes, lyrics_segments)
            print(f"✅ Mapped {len(mapped_notes)} notes to lyrics")
        
        # Create result
        result = AnalysisResult(
            audio_file=audio_path,
            vocal_audio_path=vocal_audio_path,
            notes=notes,
            lyrics_segments=lyrics_segments,
            mapped_notes=mapped_notes
        )
        
        # Save results
        notes_output_path = self.output_dir / f"{audio_path.stem}_notes.txt"
        result.save_notes_to_file(notes_output_path)
        print(f"📄 Saved analysis to: {notes_output_path}")
        
        return result
    
    def _parse_lyrics(self, lyrics_text: str) -> List[LyricsSegment]:
        """
        Parse lyrics text into segments.
        
        This is a basic implementation that splits by lines.
        In a real system, you'd want to use lyrics with timestamps
        or sync with existing lyrics files (LRC, SRT, etc.).
        """
        lines = [line.strip() for line in lyrics_text.split('\n') if line.strip()]
        
        # For now, create equal-duration segments
        # In practice, you'd parse actual timing information
        segments = []
        if lines:
            segment_duration = 5.0  # Default 5 seconds per line
            for i, line in enumerate(lines):
                start_time = i * segment_duration
                end_time = (i + 1) * segment_duration
                segments.append(LyricsSegment(
                    text=line,
                    start_time=start_time,
                    end_time=end_time
                ))
        
        return segments
    
    def _map_notes_to_lyrics(self, 
                           notes: List,
                           lyrics_segments: List[LyricsSegment]) -> List[NoteWithLyrics]:
        """
        Map detected notes to lyrics segments based on timing.
        """
        mapped_notes = []
        
        for note in notes:
            # Find the lyrics segment that overlaps with this note
            matching_segment = None
            for segment in lyrics_segments:
                if (note.start_time < segment.end_time and 
                    note.end_time > segment.start_time):
                    matching_segment = segment
                    break
            
            # Extract specific lyrics text for this note
            lyrics_text = ""
            if matching_segment:
                # For simplicity, just use the full segment text
                # In practice, you'd want more sophisticated text alignment
                lyrics_text = matching_segment.text
            else:
                lyrics_text = "[instrumental]"
            
            mapped_note = NoteWithLyrics(
                note=note,
                lyrics_segment=matching_segment,
                lyrics_text=lyrics_text
            )
            mapped_notes.append(mapped_note)
        
        return mapped_notes