import librosa
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Optional, List
import os
import pickle
from sklearn.preprocessing import StandardScaler
from scipy.stats import skew, kurtosis


class MelSpectrogramExtractor:
    """
    Mel-Spectrogram feature extractor for deepfake audio detection.
    
    Extracts Log-Mel Spectrograms from audio signals and converts them
    into feature vectors suitable for ML classifiers.
    """
    
    def __init__(self, 
                 n_mels: int = 128,
                 n_fft: int = 2048,
                 hop_length: int = 512,
                 fmin: float = 80.0,
                 fmax: float = 8000.0,
                 sr: int = 16000):
        """
        Initialize the Mel-Spectrogram extractor.
        
        Args:
            n_mels: Number of mel bands
            n_fft: FFT window size
            hop_length: Hop length for STFT
            fmin: Minimum frequency
            fmax: Maximum frequency
            sr: Sample rate
        """
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.fmin = fmin
        self.fmax = fmax
        self.sr = sr
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract Log-Mel Spectrogram from audio signal.
        
        Args:
            audio: Input audio signal
            
        Returns:
            Log-Mel Spectrogram (2D array)
        """
        # Extract mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sr,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            fmin=self.fmin,
            fmax=self.fmax,
            power=2.0
        )
        
        # Convert to log scale (dB)
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        return log_mel_spec
    
    def flatten_spectrogram(self, mel_spec: np.ndarray) -> np.ndarray:
        """
        Flatten 2D mel spectrogram into 1D feature vector.
        
        Args:
            mel_spec: 2D mel spectrogram
            
        Returns:
            Flattened 1D feature vector
        """
        # Flatten the spectrogram
        flattened = mel_spec.flatten()
        
        return flattened
    
    def extract_statistical_features(self, mel_spec: np.ndarray) -> np.ndarray:
        """
        Extract statistical features from mel spectrogram.
        
        Args:
            mel_spec: 2D mel spectrogram
            
        Returns:
            Statistical feature vector
        """
        features = []
        
        # Global statistics
        features.extend([
            np.mean(mel_spec),
            np.std(mel_spec),
            np.min(mel_spec),
            np.max(mel_spec),
            np.median(mel_spec),
            skew(mel_spec.flatten()),
            kurtosis(mel_spec.flatten())
        ])
        
        # Band-wise statistics (split into frequency bands)
        n_bands = 4
        band_size = mel_spec.shape[0] // n_bands
        
        for i in range(n_bands):
            start_idx = i * band_size
            end_idx = (i + 1) * band_size if i < n_bands - 1 else mel_spec.shape[0]
            
            band = mel_spec[start_idx:end_idx, :]
            
            features.extend([
                np.mean(band),
                np.std(band),
                np.max(band),
                np.min(band)
            ])
        
        # Temporal statistics (frame-wise)
        frame_means = np.mean(mel_spec, axis=0)
        frame_stds = np.std(mel_spec, axis=0)
        
        features.extend([
            np.mean(frame_means),
            np.std(frame_means),
            np.mean(frame_stds),
            np.std(frame_stds)
        ])
        
        return np.array(features)
    
    def extract_delta_features(self, mel_spec: np.ndarray) -> np.ndarray:
        """
        Extract delta and delta-delta features from mel spectrogram.
        
        Args:
            mel_spec: 2D mel spectrogram
            
        Returns:
            Combined feature vector with delta features
        """
        # Calculate delta features (first derivative)
        delta = librosa.feature.delta(mel_spec)
        
        # Calculate delta-delta features (second derivative)
        delta2 = librosa.feature.delta(mel_spec, order=2)
        
        # Flatten all features
        original_flat = mel_spec.flatten()
        delta_flat = delta.flatten()
        delta2_flat = delta2.flatten()
        
        # Concatenate all features
        combined_features = np.concatenate([original_flat, delta_flat, delta2_flat])
        
        return combined_features
    
    def extract_comprehensive_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract comprehensive feature set combining multiple approaches.
        
        Args:
            audio: Input audio signal
            
        Returns:
            Comprehensive feature vector
        """
        # Extract base mel spectrogram
        mel_spec = self.extract_mel_spectrogram(audio)
        
        # Extract different feature types
        flattened = self.flatten_spectrogram(mel_spec)
        statistical = self.extract_statistical_features(mel_spec)
        delta_features = self.extract_delta_features(mel_spec)
        
        # Combine all features
        comprehensive_features = np.concatenate([
            flattened,
            statistical,
            delta_features
        ])
        
        return comprehensive_features
    
    def extract_features_from_file(self, audio_path: str, 
                                 feature_type: str = 'comprehensive') -> np.ndarray:
        """
        Extract features directly from audio file.
        
        Args:
            audio_path: Path to audio file
            feature_type: Type of features ('flattened', 'statistical', 'delta', 'comprehensive')
            
        Returns:
            Feature vector
        """
        # Load audio
        audio, sr = librosa.load(audio_path, sr=self.sr, mono=True)
        
        # Extract mel spectrogram
        mel_spec = self.extract_mel_spectrogram(audio)
        
        # Extract features based on type
        if feature_type == 'flattened':
            features = self.flatten_spectrogram(mel_spec)
        elif feature_type == 'statistical':
            features = self.extract_statistical_features(mel_spec)
        elif feature_type == 'delta':
            features = self.extract_delta_features(mel_spec)
        elif feature_type == 'comprehensive':
            features = self.extract_comprehensive_features(audio)
        else:
            raise ValueError(f"Unknown feature type: {feature_type}")
        
        return features
    
    def fit_scaler(self, features_list: List[np.ndarray]) -> None:
        """
        Fit the StandardScaler on training features.
        
        Args:
            features_list: List of feature vectors
        """
        # Stack all features
        all_features = np.vstack(features_list)
        
        # Fit scaler
        self.scaler.fit(all_features)
        self.is_fitted = True
    
    def normalize_features(self, features: np.ndarray) -> np.ndarray:
        """
        Normalize features using fitted scaler.
        
        Args:
            features: Feature vector
            
        Returns:
            Normalized feature vector
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted. Call fit_scaler() first.")
        
        # Reshape for scaler
        features_reshaped = features.reshape(1, -1)
        
        # Normalize
        normalized = self.scaler.transform(features_reshaped)
        
        return normalized.flatten()
    
    def batch_extract_features(self, audio_paths: List[str], 
                             feature_type: str = 'comprehensive',
                             normalize: bool = False) -> np.ndarray:
        """
        Extract features from multiple audio files.
        
        Args:
            audio_paths: List of audio file paths
            feature_type: Type of features to extract
            normalize: Whether to normalize features
            
        Returns:
            Array of feature vectors
        """
        print(f"\n[DEBUG] Starting batch feature extraction")
        print(f"[DEBUG] Total audio paths provided: {len(audio_paths)}")
        
        features_list = []
        
        for i, audio_path in enumerate(audio_paths):
            print(f"[DEBUG] Processing file {i+1}/{len(audio_paths)}: {audio_path}")
            
            # Check if file exists
            if not os.path.exists(audio_path):
                print(f"[ERROR] File does not exist: {audio_path}")
                continue
            
            try:
                features = self.extract_features_from_file(audio_path, feature_type)
                print(f"[SUCCESS] Extracted features from {audio_path}, shape: {features.shape}")
                features_list.append(features)
            except Exception as e:
                print(f"[ERROR] processing {audio_path}: {str(e)}")
                import traceback
                print(f"[DEBUG] Full traceback:\n{traceback.format_exc()}")
                continue
        
        if not features_list:
            print(f"[CRITICAL ERROR] No features were successfully extracted from {len(audio_paths)} files!")
            print(f"[DEBUG] All attempted paths:")
            for path in audio_paths:
                print(f"   - {path} (exists: {os.path.exists(path)})")
            raise ValueError("No features were successfully extracted.")
        
        print(f"[SUCCESS] Successfully extracted features from {len(features_list)} files")
        
        # Convert to numpy array
        features_array = np.array(features_list)
        print(f"[DEBUG] Features array shape: {features_array.shape}")
        
        # Normalize if requested
        if normalize:
            if not self.is_fitted:
                print(f"[DEBUG] Fitting scaler on {len(features_list)} feature vectors")
                self.fit_scaler(features_list)
            
            print(f"[DEBUG] Normalizing features...")
            normalized_features = []
            for i, features in enumerate(features_list):
                try:
                    normalized = self.normalize_features(features)
                    normalized_features.append(normalized)
                    if i < 3:  # Show first few
                        print(f"[DEBUG] Normalized features {i+1}: mean={np.mean(normalized):.4f}, std={np.std(normalized):.4f}")
                except Exception as e:
                    print(f"[ERROR] normalizing features {i+1}: {str(e)}")
                    continue
            
            features_array = np.array(normalized_features)
            print(f"[DEBUG] Normalized features array shape: {features_array.shape}")
        
        return features_array
    
    def plot_mel_spectrogram(self, audio: np.ndarray, 
                           title: str = "Mel Spectrogram",
                           save_path: Optional[str] = None) -> None:
        """
        Plot mel spectrogram.
        
        Args:
            audio: Input audio signal
            title: Plot title
            save_path: Path to save the plot
        """
        # Extract mel spectrogram
        mel_spec = self.extract_mel_spectrogram(audio)
        
        # Create plot
        plt.figure(figsize=(12, 8))
        
        # Plot spectrogram
        librosa.display.specshow(
            mel_spec,
            sr=self.sr,
            hop_length=self.hop_length,
            x_axis='time',
            y_axis='mel',
            cmap='viridis'
        )
        
        plt.colorbar(format='%+2.0f dB')
        plt.title(title)
        plt.xlabel('Time (s)')
        plt.ylabel('Frequency (Hz)')
        plt.tight_layout()
        
        # Save if path provided
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def save_features(self, features: np.ndarray, save_path: str) -> None:
        """
        Save extracted features to file.
        
        Args:
            features: Feature array
            save_path: Path to save features
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Save features
        with open(save_path, 'wb') as f:
            pickle.dump(features, f)
    
    def load_features(self, load_path: str) -> np.ndarray:
        """
        Load features from file.
        
        Args:
            load_path: Path to load features from
            
        Returns:
            Loaded feature array
        """
        with open(load_path, 'rb') as f:
            features = pickle.load(f)
        
        return features
    
    def save_scaler(self, save_path: str) -> None:
        """
        Save the fitted scaler.
        
        Args:
            save_path: Path to save scaler
        """
        if not self.is_fitted:
            raise ValueError("Scaler not fitted.")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Save scaler
        with open(save_path, 'wb') as f:
            pickle.dump(self.scaler, f)
    
    def load_scaler(self, load_path: str) -> None:
        """
        Load a fitted scaler.
        
        Args:
            load_path: Path to load scaler from
        """
        with open(load_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        self.is_fitted = True


# Example usage and testing
if __name__ == "__main__":
    # Initialize feature extractor
    extractor = MelSpectrogramExtractor()
    
    print("Mel-Spectrogram Feature Extractor initialized successfully!")
    print(f"Configuration:")
    print(f"  - Sample rate: {extractor.sr} Hz")
    print(f"  - Mel bands: {extractor.n_mels}")
    print(f"  - FFT size: {extractor.n_fft}")
    print(f"  - Hop length: {extractor.hop_length}")
    print(f"  - Frequency range: {extractor.fmin}-{extractor.fmax} Hz")
    
    # Test with a sample audio file (if available)
    # audio_path = "path/to/sample.wav"
    # features = extractor.extract_features_from_file(audio_path, 'comprehensive')
    # print(f"Extracted feature vector shape: {features.shape}")
    
    print("\nFeature extraction methods available:")
    print("  - flattened: Basic flattened mel spectrogram")
    print("  - statistical: Statistical features from mel spectrogram")
    print("  - delta: Delta and delta-delta features")
    print("  - comprehensive: Combined all features")
