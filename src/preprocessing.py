import librosa
import numpy as np
import scipy.signal
from scipy.signal import butter, sosfilt
import soundfile as sf
import os
from typing import Tuple, Optional


class AudioPreprocessor:
    """
    Audio preprocessing pipeline for deepfake audio detection.
    
    Handles:
    - Audio loading and resampling to 16kHz
    - Amplitude normalization
    - Noise reduction using band-pass filtering
    """
    
    def __init__(self, target_sr: int = 16000):
        """
        Initialize the preprocessor.
        
        Args:
            target_sr: Target sample rate (default: 16000 Hz)
        """
        self.target_sr = target_sr
        self.min_freq = 80  # Minimum frequency for band-pass filter (Hz)
        self.max_freq = 8000  # Maximum frequency for band-pass filter (Hz)
    
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file and resample to target sample rate.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        try:
            # Load audio with librosa (automatically resamples)
            audio, sr = librosa.load(audio_path, sr=self.target_sr, mono=True)
            return audio, sr
        except Exception as e:
            raise ValueError(f"Error loading audio file {audio_path}: {str(e)}")
    
    def normalize_amplitude(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio amplitude to [-1, 1] range.
        
        Args:
            audio: Input audio signal
            
        Returns:
            Normalized audio signal
        """
        # Find the maximum absolute value
        max_val = np.max(np.abs(audio))
        
        # Avoid division by zero
        if max_val > 0:
            normalized = audio / max_val
        else:
            normalized = audio
        
        return normalized
    
    def apply_bandpass_filter(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Apply band-pass filter to reduce noise.
        
        Args:
            audio: Input audio signal
            sr: Sample rate
            
        Returns:
            Filtered audio signal
        """
        # Design butterworth band-pass filter
        nyquist = sr / 2
        low = self.min_freq / nyquist
        high = self.max_freq / nyquist
        
        # Ensure frequencies are within valid range
        low = max(0.001, min(low, 0.999))
        high = max(0.001, min(high, 0.999))
        
        if low >= high:
            # If filter parameters are invalid, return original audio
            return audio
        
        try:
            # Create SOS filter for better numerical stability
            sos = butter(N=4, Wn=[low, high], btype='band', output='sos')
            filtered_audio = sosfilt(sos, audio)
            return filtered_audio
        except Exception as e:
            print(f"Warning: Band-pass filter failed, using original audio: {str(e)}")
            return audio
    
    def remove_silence(self, audio: np.ndarray, sr: int, 
                      silence_threshold: float = 0.01, 
                      min_silence_duration: float = 0.1) -> np.ndarray:
        """
        Remove silence from beginning and end of audio.
        
        Args:
            audio: Input audio signal
            sr: Sample rate
            silence_threshold: Threshold for detecting silence
            min_silence_duration: Minimum silence duration in seconds
            
        Returns:
            Audio with silence removed
        """
        # Calculate frame length
        frame_length = int(0.025 * sr)  # 25ms frames
        hop_length = int(0.01 * sr)     # 10ms hop
        
        # Calculate RMS energy
        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
        
        # Find non-silent regions
        non_silent = rms > silence_threshold
        
        if not np.any(non_silent):
            # If entire audio is silent, return original
            return audio
        
        # Find start and end indices
        start_idx = np.where(non_silent)[0][0] * hop_length
        end_idx = np.where(non_silent)[0][-1] * hop_length + frame_length
        
        # Ensure indices are within bounds
        start_idx = max(0, start_idx)
        end_idx = min(len(audio), end_idx)
        
        return audio[start_idx:end_idx]
    
    def preprocess_audio(self, audio_path: str, 
                         remove_silence_flag: bool = True) -> np.ndarray:
        """
        Complete preprocessing pipeline.
        
        Args:
            audio_path: Path to audio file
            remove_silence_flag: Whether to remove silence
            
        Returns:
            Preprocessed audio signal
        """
        # Load and resample audio
        audio, sr = self.load_audio(audio_path)
        
        # Normalize amplitude
        audio = self.normalize_amplitude(audio)
        
        # Apply band-pass filter for noise reduction
        audio = self.apply_bandpass_filter(audio, sr)
        
        # Remove silence if requested
        if remove_silence_flag:
            audio = self.remove_silence(audio, sr)
        
        # Final normalization after filtering
        audio = self.normalize_amplitude(audio)
        
        return audio
    
    def save_processed_audio(self, audio: np.ndarray, 
                           output_path: str, sr: int = None) -> None:
        """
        Save processed audio to file.
        
        Args:
            audio: Processed audio signal
            output_path: Output file path
            sr: Sample rate (uses target_sr if None)
        """
        if sr is None:
            sr = self.target_sr
        
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save audio file
        sf.write(output_path, audio, sr)
    
    def batch_preprocess(self, input_dir: str, output_dir: str, 
                        file_extensions: list = ['.wav', '.mp3', '.flac']) -> list:
        """
        Batch preprocess all audio files in a directory.
        
        Args:
            input_dir: Directory containing raw audio files
            output_dir: Directory to save processed files
            file_extensions: List of supported file extensions
            
        Returns:
            List of successfully processed file paths
        """
        processed_files = []
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Process each audio file
        for filename in os.listdir(input_dir):
            # Check file extension
            if any(filename.lower().endswith(ext) for ext in file_extensions):
                input_path = os.path.join(input_dir, filename)
                
                try:
                    # Preprocess audio
                    processed_audio = self.preprocess_audio(input_path)
                    
                    # Save processed audio
                    output_path = os.path.join(output_dir, f"processed_{filename}")
                    self.save_processed_audio(processed_audio, output_path)
                    
                    processed_files.append(output_path)
                    print(f"Processed: {filename}")
                    
                except Exception as e:
                    print(f"Error processing {filename}: {str(e)}")
        
        return processed_files


# Example usage and testing
if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = AudioPreprocessor(target_sr=16000)
    
    # Example usage
    print("Audio Preprocessor initialized successfully!")
    print(f"Target sample rate: {preprocessor.target_sr} Hz")
    print(f"Band-pass filter range: {preprocessor.min_freq}-{preprocessor.max_freq} Hz")
    
    # Test with a sample audio file (if available)
    # audio_path = "path/to/sample.wav"
    # processed_audio = preprocessor.preprocess_audio(audio_path)
    # print(f"Processed audio shape: {processed_audio.shape}")
