"""Interface for pitch detection components."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class Note:
    """Represents a detected musical note."""
    start_time: float  # seconds
    end_time: float    # seconds
    pitch: float       # MIDI note number
    confidence: float  # detection confidence [0, 1]
    
    @property
    def duration(self) -> float:
        """Get note duration in seconds."""
        return self.end_time - self.start_time
    
    @property
    def note_name(self) -> str:
        """Convert MIDI pitch to note name (e.g., C4, F#3)."""
        if self.pitch <= 0:
            return "N/A"
        
        note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        octave = int(self.pitch // 12) - 1
        note = note_names[int(self.pitch % 12)]
        return f"{note}{octave}"


class PitchDetector(ABC):
    """Abstract base class for pitch detection implementations."""
    
    @abstractmethod
    def detect_notes(self, audio: np.ndarray, sample_rate: int) -> List[Note]:
        """
        Detect musical notes from audio.
        
        Args:
            audio: Audio samples as numpy array
            sample_rate: Sample rate of the audio
            
        Returns:
            List of detected notes with timing and pitch information
        """
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Get the name of this pitch detector."""
        pass