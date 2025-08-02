"""Basic Pitch implementation for note detection with CUDA support."""

from typing import List
import numpy as np
try:
    import tensorflow as tf
    from basic_pitch.inference import predict
    from basic_pitch import ICASSP_2022_MODEL_PATH
    BASIC_PITCH_AVAILABLE = True
except ImportError:
    BASIC_PITCH_AVAILABLE = False
    tf = None

from ..interfaces.pitch_detector import PitchDetector, Note


class BasicPitchDetector(PitchDetector):
    """Basic Pitch implementation for musical note detection with GPU acceleration."""
    
    def __init__(self, 
                 onset_threshold: float = 0.5,
                 frame_threshold: float = 0.3,
                 minimum_note_length: float = 0.1,
                 minimum_frequency: float = 80.0,
                 maximum_frequency: float = 2000.0,
                 use_gpu: bool = True):
        """
        Initialize Basic Pitch detector.
        
        Args:
            onset_threshold: Threshold for note onset detection [0, 1]
            frame_threshold: Threshold for frame-wise note detection [0, 1]
            minimum_note_length: Minimum note duration in seconds
            minimum_frequency: Minimum frequency to detect (Hz)
            maximum_frequency: Maximum frequency to detect (Hz)
            use_gpu: Whether to use GPU acceleration (recommended for GTX 1080 TI)
        """
        if not BASIC_PITCH_AVAILABLE:
            raise ImportError(
                "Basic Pitch не установлен. Установите его:\n"
                "conda install tensorflow\n"
                "pip install basic-pitch\n"
                "Или используйте LibrosaDetector"
            )
            
        self.onset_threshold = onset_threshold
        self.frame_threshold = frame_threshold
        self.minimum_note_length = minimum_note_length
        self.minimum_frequency = minimum_frequency
        self.maximum_frequency = maximum_frequency
        self.use_gpu = use_gpu
        self.model_path = ICASSP_2022_MODEL_PATH
        
        # Configure GPU settings for GTX 1080 TI
        self._setup_gpu()
    
    def _setup_gpu(self):
        """Setup GPU configuration for optimal performance on GTX 1080 TI."""
        if self.use_gpu:
            # Check if CUDA is available
            gpus = tf.config.experimental.list_physical_devices('GPU')
            if gpus:
                try:
                    # Enable memory growth to prevent OOM errors
                    for gpu in gpus:
                        tf.config.experimental.set_memory_growth(gpu, True)
                    
                    print(f"🎮 Using GPU acceleration: {len(gpus)} GPU(s) found")
                    for i, gpu in enumerate(gpus):
                        print(f"   GPU {i}: {gpu.name}")
                        
                except RuntimeError as e:
                    print(f"⚠️  GPU setup warning: {e}")
            else:
                print("⚠️  No GPU found, falling back to CPU")
                self.use_gpu = False
        else:
            print("🖥️  Using CPU (GPU disabled)")
    
    def detect_notes(self, audio: np.ndarray, sample_rate: int) -> List[Note]:
        """
        Detect notes using Basic Pitch with GPU acceleration.
        
        Args:
            audio: Audio samples as numpy array
            sample_rate: Sample rate of the audio
            
        Returns:
            List of detected notes with timing and pitch information
        """
        print(f"🎼 Running Basic Pitch inference...")
        print(f"   Audio length: {len(audio)/sample_rate:.2f}s")
        print(f"   Sample rate: {sample_rate}Hz")
        print(f"   Using {'GPU' if self.use_gpu else 'CPU'}")
        
        # Run Basic Pitch inference
        try:
            with tf.device('/GPU:0' if self.use_gpu and tf.config.list_physical_devices('GPU') else '/CPU:0'):
                model_output, midi_data, note_events = predict(
                    audio,
                    sample_rate,
                    model_path=self.model_path,
                    onset_threshold=self.onset_threshold,
                    frame_threshold=self.frame_threshold,
                    minimum_note_length=self.minimum_note_length,
                    minimum_frequency=self.minimum_frequency,
                    maximum_frequency=self.maximum_frequency
                )
        except Exception as e:
            print(f"⚠️  GPU inference failed, falling back to CPU: {e}")
            # Fallback to CPU if GPU fails
            with tf.device('/CPU:0'):
                model_output, midi_data, note_events = predict(
                    audio,
                    sample_rate,
                    model_path=self.model_path,
                    onset_threshold=self.onset_threshold,
                    frame_threshold=self.frame_threshold,
                    minimum_note_length=self.minimum_note_length,
                    minimum_frequency=self.minimum_frequency,
                    maximum_frequency=self.maximum_frequency
                )
        
        # Convert note events to our Note format
        notes = []
        for note_event in note_events:
            # note_event format: [start_time, end_time, pitch, velocity, confidence]
            if len(note_event) >= 5:
                start_time, end_time, pitch, velocity, confidence = note_event[:5]
            elif len(note_event) >= 3:
                # Fallback for different format
                start_time, end_time, pitch = note_event[:3]
                confidence = 1.0  # Default confidence if not provided
            else:
                continue  # Skip invalid events
            
            note = Note(
                start_time=float(start_time),
                end_time=float(end_time),
                pitch=float(pitch),
                confidence=float(confidence)
            )
            notes.append(note)
        
        # Sort notes by start time
        notes.sort(key=lambda n: n.start_time)
        
        print(f"✅ Detected {len(notes)} notes")
        return notes
    
    @property
    def name(self) -> str:
        """Get the name of this pitch detector."""
        device = "GPU" if self.use_gpu else "CPU"
        return f"Basic Pitch ({device})"