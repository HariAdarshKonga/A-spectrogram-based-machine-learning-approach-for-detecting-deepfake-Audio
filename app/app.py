import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import sys
from io import BytesIO
import base64
from typing import Tuple, Optional
import soundfile as sf

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from src.simple_audio import SimpleAudioProcessor

# Set page configuration
st.set_page_config(
    page_title="A SPECTROGRAM-BASED MACHINE LEARNING APPROACH FOR DETECTING DEEPFAKE AUDIO",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .result-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
    }
    .real-result {
        background-color: #d4edda;
        border: 2px solid #28a745;
        color: #155724;
    }
    .fake-result {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
        color: #721c24;
    }
    .confidence-meter {
        font-size: 1.2rem;
        font-weight: bold;
        margin: 1rem 0;
        
    }
    .info-box {
        background-color: #e7f3ff;
        border-left: 4px solid #1f77b4;
        padding: 1rem;
        margin: 1rem 0;
        color: #0b3c5d;
    }
    /* Hide Deploy button */
    button[kind="header"] {
    display: none;
}

/* Hide top toolbar (three dots & deploy area) */
[data-testid="stToolbar"] {
    display: none;
}

/* Hide footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

class SimpleDeepfakeApp:
    """
    Simplified Streamlit application for deepfake audio detection.
    """
    
    def __init__(self):
        """Initialize the application."""
        self.processor = SimpleAudioProcessor()
        self.model = None
        self.label_encoder = None
        self.model_loaded = False
        
        # Model paths
        self.model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
        self.xgb_model_path = os.path.join(self.model_dir, 'xgboost_model.joblib')
        self.encoder_path = os.path.join(self.model_dir, 'label_encoder.joblib')
    
    def load_model(self):
        """Load the trained model and components."""
        try:
            if os.path.exists(self.xgb_model_path):
                self.model = joblib.load(self.xgb_model_path)
                self.label_encoder = joblib.load(self.encoder_path)
                self.model_loaded = True
                return True
            else:
                return False
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            return False
    
    def preprocess_audio(self, audio_file) -> Tuple[np.ndarray, int]:
        """
        Preprocess uploaded audio file.
        
        Args:
            audio_file: Uploaded audio file
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        # Read audio file
        audio_bytes = audio_file.read()
        
        # Use soundfile to load audio
        audio, sr = sf.read(BytesIO(audio_bytes))
        
        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        # Resample if needed
        if sr != 16000:
            ratio = 16000 / sr
            new_length = int(len(audio) * ratio)
            indices = np.linspace(0, len(audio) - 1, new_length)
            audio = np.interp(indices, np.arange(len(audio)), audio)
            sr = 16000
        
        # Normalize
        audio = self.processor.normalize_amplitude(audio)
        
        return audio, sr
    
    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract features from preprocessed audio.
        
        Args:
            audio: Preprocessed audio signal
            
        Returns:
            Feature vector
        """
        features = self.processor.extract_simple_features(audio, 16000)
        return features
    
    def predict_audio(self, features: np.ndarray) -> Tuple[str, float]:
        """
        Make prediction on audio features.
        
        Args:
            features: Feature vector
            
        Returns:
            Tuple of (prediction, confidence)
        """
        if not self.model_loaded:
            raise ValueError("Model not loaded")
        
        # Make prediction
        prediction_encoded = self.model.predict([features])[0]
        prediction_proba = self.model.predict_proba([features])[0]
        
        # Decode prediction
        prediction = self.label_encoder.inverse_transform([prediction_encoded])[0]
        confidence = np.max(prediction_proba)
        
        return prediction, confidence
    
    def plot_waveform(self, audio: np.ndarray, sr: int):
        """
        Plot audio waveform.
        
        Args:
            audio: Audio signal
            sr: Sample rate
        """
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 4))
        
        # Time axis
        time = np.linspace(0, len(audio) / sr, len(audio))
        
        # Plot waveform
        ax.plot(time, audio, color='blue', linewidth=0.5)
        ax.set_title('Audio Waveform', fontsize=16, fontweight='bold')
        ax.set_xlabel('Time (s)', fontsize=12)
        ax.set_ylabel('Amplitude', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        return fig
    
    def plot_spectrum(self, audio: np.ndarray, sr: int):
        """
        Plot frequency spectrum.
        
        Args:
            audio: Audio signal
            sr: Sample rate
        """
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 4))
        
        # Compute FFT
        fft = np.fft.fft(audio)
        magnitude = np.abs(fft[:len(fft)//2])
        freqs = np.fft.fftfreq(len(audio), 1/sr)[:len(fft)//2]
        
        # Plot spectrum
        ax.plot(freqs, magnitude, color='red', linewidth=0.5)
        ax.set_title('Frequency Spectrum', fontsize=16, fontweight='bold')
        ax.set_xlabel('Frequency (Hz)', fontsize=12)
        ax.set_ylabel('Magnitude', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 8000)  # Show up to 8kHz
        
        return fig
    
    def create_audio_player(self, audio: np.ndarray, sr: int):
        """
        Create an audio player for the uploaded audio.
        
        Args:
            audio: Audio signal
            sr: Sample rate
        """
        # Save audio to temporary file
        temp_path = "temp_audio.wav"
        sf.write(temp_path, audio, sr)
        
        # Read audio file and create player
        with open(temp_path, "rb") as audio_file:
            audio_bytes = audio_file.read()
        
        # Create audio player
        b64 = base64.b64encode(audio_bytes).decode()
        md = f"""
        <audio controls autoplay>
        <source src="data:audio/wav;base64,{b64}" type="audio/wav">
        </audio>
        """
        
        # Clean up temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        return md
    
    def run(self):
        """Run the Streamlit application."""
        # Header
        st.markdown('<h1 class="main-header">🎵 A SPECTROGRAM-BASED MACHINE LEARNING APPROACH FOR DETECTING DEEPFAKE AUDIO</h1>', 
                   unsafe_allow_html=True)
        
        
        # Load model
        if not self.load_model():
            st.error("""
            ⚠️ **Model Not Found!**
            
            Please train the model first by running:
            ```bash
            python simple_train.py
            ```
            """)
            return
        
       
        
        # File upload
        st.markdown('<h2 class="sub-header">📁 Upload Audio File</h2>', 
                   unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Choose an audio file...",
            type=['wav', 'mp3', 'flac'],
            help="Supported formats: WAV, MP3, FLAC"
        )
        
        if uploaded_file is not None:
            # Display file information
            st.markdown(f"""
            <div class="info-box">
            <strong>📄 File Details:</strong><br>
            Name: {uploaded_file.name}<br>
            Size: {uploaded_file.size / 1024:.1f} KB<br>
            Type: {uploaded_file.type}
            </div>
            """, unsafe_allow_html=True)
            
            # Process audio
            with st.spinner("Processing audio..."):
                try:
                    # Preprocess audio
                    audio, sr = self.preprocess_audio(uploaded_file)
                    
                    # Create columns for layout
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        st.markdown('<h3 class="sub-header">🎧 Audio Player</h3>', 
                                   unsafe_allow_html=True)
                        
                        # Create audio player
                        audio_html = self.create_audio_player(audio, sr)
                        st.markdown(audio_html, unsafe_allow_html=True)
                        
                        # Audio statistics
                        st.markdown("**📊 Audio Statistics:**")
                        st.write(f"- Duration: {len(audio)/sr:.2f} seconds")
                        st.write(f"- Sample Rate: {sr} Hz")
                        st.write(f"- Max Amplitude: {np.max(np.abs(audio)):.4f}")
                    
                    with col2:
                        st.markdown('<h3 class="sub-header">📈 Audio Visualization</h3>', 
                                   unsafe_allow_html=True)
                        
                        # Plot waveform
                        fig1 = self.plot_waveform(audio, sr)
                        st.pyplot(fig1)
                        plt.close()
                        
                        # Plot spectrum
                        fig2 = self.plot_spectrum(audio, sr)
                        st.pyplot(fig2)
                        plt.close()
                    
                    # Extract features and predict
                    with st.spinner("Analyzing audio patterns..."):
                        features = self.extract_features(audio)
                        prediction, confidence = self.predict_audio(features)
                    
                    # Display results
                    st.markdown('<h2 class="sub-header">🔍 Detection Results</h2>', 
                               unsafe_allow_html=True)
                    
                    # Result styling based on prediction
                    if prediction == "REAL":
                        result_class = "real-result"
                        emoji = "✅"
                        message = "This audio appears to be AUTHENTIC"
                    else:
                        result_class = "fake-result"
                        emoji = "⚠️"
                        message = "This audio appears to be DEEPFAKE"
                    
                    # Display prediction
                    st.markdown(f"""
                    <div class="result-box {result_class}">
                        <div style="font-size: 3rem; margin-bottom: 1rem;">{emoji}</div>
                        <div style="font-size: 1.8rem; font-weight: bold; margin-bottom: 0.5rem;">
                            {prediction}
                        </div>
                        <div style="font-size: 1.1rem;">{message}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    
                    
                    
                except Exception as e:
                    st.error(f"Error processing audio: {str(e)}")
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style="text-align: center; color: #666; margin-top: 2rem;">
        <strong>🔬 Technical Details:</strong> This system uses ensemble learning with 
        Random Forest, Gradient Boosting, and XGBoost models trained on statistical 
        and spectral features for deepfake audio detection.
        </div>
        """, unsafe_allow_html=True)


# Run the application
if __name__ == "__main__":
    app = SimpleDeepfakeApp()
    app.run()
