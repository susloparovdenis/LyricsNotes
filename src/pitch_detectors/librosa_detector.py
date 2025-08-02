"""Librosa-based implementation for note detection."""

from typing import List
import numpy as np
import librosa
from scipy import signal

from ..interfaces.pitch_detector import PitchDetector, Note


class LibrosaDetector(PitchDetector):
    """Librosa-based implementation for musical note detection."""
    
    def __init__(self, 
                 fmin: float = 80.0,
                 fmax: float = 2000.0,
                 threshold: float = 0.1,
                 minimum_note_length: float = 0.1,
                 frame_length: int = 2048,
                 hop_length: int = 512):
        """
        Initialize Librosa detector.
        
        Args:
            fmin: Minimum frequency to detect (Hz)
            fmax: Maximum frequency to detect (Hz)
            threshold: Threshold for pitch detection
            minimum_note_length: Minimum note duration in seconds
            frame_length: Frame length for analysis
            hop_length: Hop length for analysis
        """
        self.fmin = fmin
        self.fmax = fmax
        self.threshold = threshold
        self.minimum_note_length = minimum_note_length
        self.frame_length = frame_length
        self.hop_length = hop_length
    
    def detect_notes(self, audio: np.ndarray, sample_rate: int) -> List[Note]:
        """
        Detect notes using librosa pitch tracking.
        
        Args:
            audio: Audio samples as numpy array
            sample_rate: Sample rate of the audio
            
        Returns:
            List of detected notes with timing and pitch information
        """
        # Use librosa's piptrack for pitch detection
        pitches, magnitudes = librosa.piptrack(
            y=audio,
            sr=sample_rate,
            fmin=self.fmin,
            fmax=self.fmax,
            frame_length=self.frame_length,
            hop_length=self.hop_length,
            threshold=self.threshold
        )
        
        # Extract fundamental frequency for each frame
        times = librosa.frames_to_time(
            np.arange(pitches.shape[1]),
            sr=sample_rate,
            hop_length=self.hop_length
        )
        
        # Find the strongest pitch in each frame
        fundamental_freqs = []
        confidences = []
        
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            confidence = magnitudes[index, t]
            
            if pitch > 0:
                fundamental_freqs.append(pitch)
                confidences.append(confidence)
            else:
                fundamental_freqs.append(0)
                confidences.append(0)
        
        # Convert to MIDI notes and normalize confidences
        midi_notes = []
        normalized_confidences = []
        
        max_conf = max(confidences) if confidences else 1.0
        for freq, conf in zip(fundamental_freqs, confidences):
            if freq > 0:
                midi_notes.append(librosa.hz_to_midi(freq))
                normalized_confidences.append(conf / max_conf if max_conf > 0 else 0)
            else:
                midi_notes.append(0)
                normalized_confidences.append(0)
        
        # Group consecutive similar pitches into notes
        notes = []
        if len(times) > 0:
            i = 0
            while i < len(midi_notes):
                # Skip silence
                if midi_notes[i] <= 0:
                    i += 1
                    continue
                
                # Start of a note
                start_time = times[i]
                current_pitch = midi_notes[i]
                current_conf = normalized_confidences[i]
                note_samples = [current_pitch]
                conf_samples = [current_conf]
                
                # Find the end of this note
                j = i + 1
                while j < len(midi_notes):
                    if midi_notes[j] <= 0:
                        break
                    
                    # Check if pitch changed significantly (more than 1 semitone)
                    pitch_diff = abs(midi_notes[j] - current_pitch)
                    if pitch_diff > 1.0:
                        break
                    
                    note_samples.append(midi_notes[j])
                    conf_samples.append(normalized_confidences[j])
                    j += 1
                
                # Calculate note properties
                end_time = times[j-1] if j-1 < len(times) else times[-1]
                duration = end_time - start_time
                
                if duration >= self.minimum_note_length:
                    # Use median pitch and mean confidence
                    final_pitch = np.median(note_samples)
                    final_conf = np.mean(conf_samples)
                    
                    note = Note(
                        start_time=float(start_time),
                        end_time=float(end_time),
                        pitch=float(final_pitch),
                        confidence=float(final_conf)
                    )
                    notes.append(note)
                
                i = j
        
        return notes
    
    @property
    def name(self) -> str:
        """Get the name of this pitch detector."""
        return "Librosa PipTrack"