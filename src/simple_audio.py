import numpy as np
import soundfile as sf
import os
from typing import Tuple, Optional

class SimpleAudioProcessor:
    """
    Simple audio processor that doesn't require librosa.
    """
    
    def __init__(self, target_sr: int = 16000):
        self.target_sr = target_sr
    
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """Load audio file using soundfile."""
        try:
            audio, sr = sf.read(audio_path)
            
            # Convert to mono if stereo
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            
            # Resample if needed (simple method)
            if sr != self.target_sr:
                # Simple linear interpolation for resampling
                ratio = self.target_sr / sr
                new_length = int(len(audio) * ratio)
                indices = np.linspace(0, len(audio) - 1, new_length)
                audio = np.interp(indices, np.arange(len(audio)), audio)
                sr = self.target_sr
            
            return audio, sr
        except Exception as e:
            raise ValueError(f"Error loading audio file {audio_path}: {str(e)}")
    
    def normalize_amplitude(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio amplitude."""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio
    
    def extract_simple_features(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract simple features without librosa."""
        # Basic statistical features
        features = [
            np.mean(audio),
            np.std(audio),
            np.max(audio),
            np.min(audio),
            np.median(audio),
            np.percentile(audio, 25),
            np.percentile(audio, 75),
        ]
        
        # Zero crossing rate
        zero_crossings = np.where(np.diff(np.sign(audio)))[0]
        zcr = len(zero_crossings) / len(audio)
        features.append(zcr)
        
        # RMS energy
        rms = np.sqrt(np.mean(audio**2))
        features.append(rms)
        
        # Simple spectral features using FFT
        fft = np.fft.fft(audio)
        magnitude = np.abs(fft[:len(fft)//2])
        
        # Spectral centroid
        freqs = np.fft.fftfreq(len(audio), 1/sr)[:len(fft)//2]
        spectral_centroid = np.sum(freqs * magnitude) / np.sum(magnitude)
        features.append(spectral_centroid)
        
        # Spectral rolloff
        cumsum = np.cumsum(magnitude)
        rolloff_point = np.where(cumsum >= 0.85 * cumsum[-1])[0]
        if len(rolloff_point) > 0:
            spectral_rolloff = freqs[rolloff_point[0]]
        else:
            spectral_rolloff = freqs[-1]
        features.append(spectral_rolloff)
        
        return np.array(features)

# Test the simple processor
if __name__ == "__main__":
    processor = SimpleAudioProcessor()
    print("Simple audio processor created successfully!")
    
    # Test with sample audio
    audio_path = "data/raw/real/real_sample_001.wav"
    if os.path.exists(audio_path):
        audio, sr = processor.load_audio(audio_path)
        features = processor.extract_simple_features(audio, sr)
        print(f"Loaded audio: shape={audio.shape}, sr={sr}")
        print(f"Extracted features: shape={features.shape}")
        print(f"Features: {features}")
    else:
        print(f"Sample audio not found at {audio_path}")
