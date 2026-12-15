import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional
import json
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class DatasetManager:
    """
    Utility class for managing datasets and file operations.
    """
    
    def __init__(self, base_dir: str = "data"):
        """
        Initialize dataset manager.
        
        Args:
            base_dir: Base directory for data
        """
        self.base_dir = Path(base_dir)
        self.raw_dir = self.base_dir / "raw"
        self.processed_dir = self.base_dir / "processed"
        
        # Create directories if they don't exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def create_sample_dataset(self, 
                            num_real: int = 50, 
                            num_fake: int = 50,
                            sample_rate: int = 16000,
                            duration: float = 3.0) -> None:
        """
        Create a sample dataset for testing purposes.
        
        Args:
            num_real: Number of real audio samples to create
            num_fake: Number of fake audio samples to create
            sample_rate: Sample rate for audio files
            duration: Duration of each audio sample in seconds
        """
        import librosa
        import soundfile as sf
        
        # Create directories
        real_dir = self.raw_dir / "real"
        fake_dir = self.raw_dir / "fake"
        real_dir.mkdir(exist_ok=True)
        fake_dir.mkdir(exist_ok=True)
        
        print(f"Creating sample dataset...")
        print(f"Real samples: {num_real}")
        print(f"Fake samples: {num_fake}")
        
        # Generate real audio samples (sine waves with noise)
        for i in range(num_real):
            # Generate audio signal
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            
            # Create a more complex signal for "real" audio
            freq1 = np.random.uniform(200, 800)  # Fundamental frequency
            freq2 = freq1 * 2  # First harmonic
            freq3 = freq1 * 3  # Second harmonic
            
            signal = (np.sin(2 * np.pi * freq1 * t) * 0.5 +
                     np.sin(2 * np.pi * freq2 * t) * 0.3 +
                     np.sin(2 * np.pi * freq3 * t) * 0.2)
            
            # Add some natural noise
            noise = np.random.normal(0, 0.05, len(t))
            signal = signal + noise
            
            # Normalize
            signal = signal / np.max(np.abs(signal))
            
            # Save audio file
            filename = f"real_sample_{i+1:03d}.wav"
            filepath = real_dir / filename
            
            # Convert to proper audio format
            audio_int16 = (signal * 32767).astype(np.int16)
            sf.write(filepath, audio_int16, sample_rate)
        
        # Generate fake audio samples (synthetic patterns)
        for i in range(num_fake):
            # Generate audio signal
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            
            # Create artificial patterns for "fake" audio
            freq1 = np.random.uniform(100, 1000)
            freq2 = np.random.uniform(100, 1000)
            
            # Less natural harmonic structure
            signal = (np.sin(2 * np.pi * freq1 * t) * 0.6 +
                     np.sin(2 * np.pi * freq2 * t) * 0.4)
            
            # Add artificial noise pattern
            noise = np.random.normal(0, 0.1, len(t))
            signal = signal + noise
            
            # Apply some artificial processing to make it sound "fake"
            signal = np.tanh(signal * 2)  # Add distortion
            
            # Normalize
            signal = signal / np.max(np.abs(signal))
            
            # Save audio file
            filename = f"fake_sample_{i+1:03d}.wav"
            filepath = fake_dir / filename
            
            # Convert to proper audio format
            audio_int16 = (signal * 32767).astype(np.int16)
            sf.write(filepath, audio_int16, sample_rate)
        
        print(f"Sample dataset created successfully!")
        print(f"Real audio: {real_dir}")
        print(f"Fake audio: {fake_dir}")
    
    def validate_dataset(self, real_dir: str = None, fake_dir: str = None) -> Dict:
        """
        Validate dataset and return statistics.
        
        Args:
            real_dir: Directory containing real audio files
            fake_dir: Directory containing fake audio files
            
        Returns:
            Dictionary with dataset statistics
        """
        if real_dir is None:
            real_dir = self.raw_dir / "real"
        if fake_dir is None:
            fake_dir = self.raw_dir / "fake"
        
        real_dir = Path(real_dir)
        fake_dir = Path(fake_dir)
        
        # Count files
        real_files = list(real_dir.glob("*.wav")) + list(real_dir.glob("*.mp3")) + list(real_dir.glob("*.flac"))
        fake_files = list(fake_dir.glob("*.wav")) + list(fake_dir.glob("*.mp3")) + list(fake_dir.glob("*.flac"))
        
        stats = {
            'real_count': len(real_files),
            'fake_count': len(fake_files),
            'total_count': len(real_files) + len(fake_files),
            'real_files': [f.name for f in real_files],
            'fake_files': [f.name for f in fake_files]
        }
        
        return stats
    
    def get_audio_info(self, audio_path: str) -> Dict:
        """
        Get information about an audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary with audio information
        """
        import librosa
        
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=None)
            
            info = {
                'duration': len(audio) / sr,
                'sample_rate': sr,
                'channels': 1,  # librosa loads as mono by default
                'max_amplitude': np.max(np.abs(audio)),
                'rms_energy': np.sqrt(np.mean(audio**2)),
                'zero_crossing_rate': np.mean(librosa.feature.zero_crossing_rate(audio)[0])
            }
            
            return info
        except Exception as e:
            return {'error': str(e)}


class VisualizationUtils:
    """
    Utility class for creating visualizations.
    """
    
    @staticmethod
    def plot_training_history(history: Dict, save_path: str = None) -> None:
        """
        Plot training history.
        
        Args:
            history: Dictionary with training history
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot accuracy
        if 'accuracy' in history:
            axes[0, 0].plot(history['accuracy'], label='Training Accuracy')
            if 'val_accuracy' in history:
                axes[0, 0].plot(history['val_accuracy'], label='Validation Accuracy')
            axes[0, 0].set_title('Model Accuracy')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Accuracy')
            axes[0, 0].legend()
        
        # Plot loss
        if 'loss' in history:
            axes[0, 1].plot(history['loss'], label='Training Loss')
            if 'val_loss' in history:
                axes[0, 1].plot(history['val_loss'], label='Validation Loss')
            axes[0, 1].set_title('Model Loss')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
        
        # Plot learning rate
        if 'learning_rate' in history:
            axes[1, 0].plot(history['learning_rate'])
            axes[1, 0].set_title('Learning Rate')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Learning Rate')
        
        # Plot metrics comparison
        if 'precision' in history and 'recall' in history and 'f1' in history:
            axes[1, 1].plot(history['precision'], label='Precision')
            axes[1, 1].plot(history['recall'], label='Recall')
            axes[1, 1].plot(history['f1'], label='F1-Score')
            axes[1, 1].set_title('Metrics Comparison')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Score')
            axes[1, 1].legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def plot_feature_distribution(features: np.ndarray, 
                                labels: np.ndarray,
                                label_names: List[str],
                                save_path: str = None) -> None:
        """
        Plot feature distribution.
        
        Args:
            features: Feature array
            labels: Label array
            label_names: Names of labels
            save_path: Path to save the plot
        """
        # Create DataFrame for easier plotting
        df = pd.DataFrame(features)
        df['label'] = [label_names[i] for i in labels]
        
        # Plot first few features
        n_features_to_plot = min(10, features.shape[1])
        
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        axes = axes.flatten()
        
        for i in range(n_features_to_plot):
            sns.boxplot(data=df, x='label', y=i, ax=axes[i])
            axes[i].set_title(f'Feature {i+1}')
            axes[i].set_xlabel('')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def plot_confusion_matrix(cm: np.ndarray,
                            class_names: List[str],
                            save_path: str = None) -> None:
        """
        Plot confusion matrix.
        
        Args:
            cm: Confusion matrix
            class_names: Names of classes
            save_path: Path to save the plot
        """
        plt.figure(figsize=(8, 6))
        
        sns.heatmap(cm,
                   annot=True,
                   fmt='d',
                   cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names)
        
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


class ModelUtils:
    """
    Utility class for model operations.
    """
    
    @staticmethod
    def save_model_metadata(model_type: str,
                          accuracy: float,
                          precision: float,
                          recall: float,
                          f1_score: float,
                          feature_count: int,
                          training_samples: int,
                          save_path: str) -> None:
        """
        Save model metadata.
        
        Args:
            model_type: Type of model
            accuracy: Model accuracy
            precision: Model precision
            recall: Model recall
            f1_score: Model F1 score
            feature_count: Number of features
            training_samples: Number of training samples
            save_path: Path to save metadata
        """
        metadata = {
            'model_type': model_type,
            'performance': {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score
            },
            'model_info': {
                'feature_count': feature_count,
                'training_samples': training_samples,
                'creation_date': pd.Timestamp.now().isoformat()
            }
        }
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Save metadata
        with open(save_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    @staticmethod
    def load_model_metadata(load_path: str) -> Dict:
        """
        Load model metadata.
        
        Args:
            load_path: Path to load metadata from
            
        Returns:
            Dictionary with model metadata
        """
        with open(load_path, 'r') as f:
            metadata = json.load(f)
        
        return metadata
    
    @staticmethod
    def compare_models(model_results: Dict[str, Dict], save_path: str = None) -> pd.DataFrame:
        """
        Compare multiple models.
        
        Args:
            model_results: Dictionary with model results
            save_path: Path to save comparison
            
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        for model_name, results in model_results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score']
            })
        
        df = pd.DataFrame(comparison_data)
        
        if save_path:
            df.to_csv(save_path, index=False)
        
        return df


class AudioUtils:
    """
    Utility class for audio operations.
    """
    
    @staticmethod
    def audio_to_spectrogram(audio: np.ndarray, 
                           sr: int,
                           n_fft: int = 2048,
                           hop_length: int = 512) -> np.ndarray:
        """
        Convert audio to spectrogram.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            n_fft: FFT window size
            hop_length: Hop length
            
        Returns:
            Spectrogram
        """
        import librosa
        
        # Compute STFT
        stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
        
        # Convert to magnitude spectrogram
        magnitude = np.abs(stft)
        
        # Convert to dB
        spectrogram = librosa.amplitude_to_db(magnitude, ref=np.max)
        
        return spectrogram
    
    @staticmethod
    def apply_augmentation(audio: np.ndarray,
                          sr: int,
                          noise_factor: float = 0.005,
                          shift_factor: float = 0.1) -> np.ndarray:
        """
        Apply audio augmentation.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            noise_factor: Noise factor
            shift_factor: Time shift factor
            
        Returns:
            Augmented audio
        """
        # Add noise
        noise = np.random.normal(0, noise_factor, len(audio))
        audio_noisy = audio + noise
        
        # Time shift
        shift = int(len(audio) * shift_factor)
        audio_shifted = np.roll(audio_noisy, shift)
        
        # Normalize
        audio_augmented = audio_shifted / np.max(np.abs(audio_shifted))
        
        return audio_augmented
    
    @staticmethod
    def calculate_snr(signal: np.ndarray, noise: np.ndarray) -> float:
        """
        Calculate Signal-to-Noise Ratio.
        
        Args:
            signal: Signal
            noise: Noise
            
        Returns:
            SNR in dB
        """
        signal_power = np.mean(signal ** 2)
        noise_power = np.mean(noise ** 2)
        
        if noise_power == 0:
            return float('inf')
        
        snr = 10 * np.log10(signal_power / noise_power)
        return snr


# Example usage
if __name__ == "__main__":
    # Initialize dataset manager
    dataset_manager = DatasetManager()
    
    # Create sample dataset
    print("Creating sample dataset...")
    dataset_manager.create_sample_dataset(num_real=10, num_fake=10)
    
    # Validate dataset
    stats = dataset_manager.validate_dataset()
    print(f"Dataset statistics: {stats}")
    
    print("Utility functions created successfully!")
