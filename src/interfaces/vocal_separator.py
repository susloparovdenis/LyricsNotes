"""Interface for vocal separation components."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union

import numpy as np


class VocalSeparator(ABC):
    """Abstract base class for vocal separation implementations."""
    
    @abstractmethod
    def separate_vocals(self, audio_path: Union[str, Path]) -> np.ndarray:
        """
        Extract vocals from an audio file.
        
        Args:
            audio_path: Path to the input audio file
            
        Returns:
            Separated vocal audio as numpy array
        """
        pass
    
    @abstractmethod
    def get_sample_rate(self) -> int:
        """Get the sample rate used by this separator."""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Get the name of this vocal separator."""
        pass