"""HT Demucs implementation for vocal separation."""

import tempfile
from pathlib import Path
from typing import Union
import subprocess
import librosa
import numpy as np

from ..interfaces.vocal_separator import VocalSeparator


class DemucsVocalSeparator(VocalSeparator):
    """HT Demucs fine-tuned v4 vocal separator implementation."""
    
    def __init__(self, model: str = "htdemucs_ft", device: str = "auto"):
        """
        Initialize Demucs vocal separator.
        
        Args:
            model: Demucs model to use (htdemucs_ft for fine-tuned v4)
            device: Device to run on ('cpu', 'cuda', or 'auto')
        """
        self.model = model
        self.device = device
        self._sample_rate = 44100  # Demucs default sample rate
    
    def separate_vocals(self, audio_path: Union[str, Path]) -> np.ndarray:
        """
        Extract vocals using HT Demucs.
        
        Args:
            audio_path: Path to input audio file
            
        Returns:
            Separated vocal audio as numpy array
        """
        audio_path = Path(audio_path)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Build demucs command - try different command formats
            # First try direct demucs command
            cmd = [
                "demucs",
                "-n", self.model,
                "-o", str(temp_path),
                "--filename", "{track}/{stem}.{ext}",
            ]
            
            if self.device != "auto":
                cmd.extend(["-d", self.device])
            
            cmd.append(str(audio_path))
            
            # Run demucs separation
            try:
                print(f"Running command: {' '.join(cmd)}")
                result = subprocess.run(
                    cmd, 
                    capture_output=True, 
                    text=True, 
                    check=True
                )
                print(f"Demucs output: {result.stdout}")
            except subprocess.CalledProcessError as e:
                # Try alternative command format
                print(f"First attempt failed: {e.stderr}")
                print("Trying alternative command format...")
                
                cmd_alt = [
                    "python", "-m", "demucs",
                    "-n", self.model,
                    "-o", str(temp_path),
                    "--filename", "{track}/{stem}.{ext}",
                ]
                
                if self.device != "auto":
                    cmd_alt.extend(["-d", self.device])
                
                cmd_alt.append(str(audio_path))
                
                try:
                    print(f"Running alternative command: {' '.join(cmd_alt)}")
                    result = subprocess.run(
                        cmd_alt, 
                        capture_output=True, 
                        text=True, 
                        check=True
                    )
                    print(f"Demucs output: {result.stdout}")
                except subprocess.CalledProcessError as e2:
                    raise RuntimeError(f"Demucs separation failed with both methods:\n1: {e.stderr}\n2: {e2.stderr}")
            
            # Find and load the vocals file
            track_name = audio_path.stem
            
            # Demucs creates a subdirectory with the model name
            model_output_dir = temp_path / self.model
            vocals_path = model_output_dir / track_name / "vocals.wav"
            
            # Try alternative path structure if first doesn't exist
            if not vocals_path.exists():
                # Try without model subdirectory
                vocals_path_alt = temp_path / track_name / "vocals.wav"
                if vocals_path_alt.exists():
                    vocals_path = vocals_path_alt
                else:
                    # List available files for debugging
                    print(f"Debug: Looking for vocals in {temp_path}")
                    if temp_path.exists():
                        for item in temp_path.rglob("*"):
                            print(f"  Found: {item}")
                    raise FileNotFoundError(f"Vocals file not found. Tried:\n1: {vocals_path}\n2: {vocals_path_alt}")
            
            # Load vocals audio
            vocals, sr = librosa.load(str(vocals_path), sr=self._sample_rate, mono=True)
            return vocals
    
    def get_sample_rate(self) -> int:
        """Get the sample rate used by Demucs."""
        return self._sample_rate
    
    @property
    def name(self) -> str:
        """Get the name of this vocal separator."""
        return f"HT Demucs ({self.model})"