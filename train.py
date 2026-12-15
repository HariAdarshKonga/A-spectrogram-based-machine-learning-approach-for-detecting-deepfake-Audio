import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import xgboost as xgb
import joblib
import os
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Import our simple audio processor
from src.simple_audio import SimpleAudioProcessor
from src.utils import DatasetManager

class SimpleDeepfakeTrainer:
    """
    Simplified trainer that works without librosa.
    """
    
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.processor = SimpleAudioProcessor()
        
        # Initialize models
        self.models = {
            'RandomForest': RandomForestClassifier(
                n_estimators=100, random_state=self.random_state, n_jobs=-1
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=100, random_state=self.random_state
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100, random_state=self.random_state,
                eval_metric='logloss', use_label_encoder=False
            )
        }
        
        self.trained_models = {}
        self.evaluation_results = {}
    
    def extract_features_from_files(self, audio_paths: List[str], labels: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Extract features from audio files."""
        print(f"[DEBUG] Extracting features from {len(audio_paths)} files...")
        
        features_list = []
        valid_labels = []
        
        for i, audio_path in enumerate(audio_paths):
            print(f"[DEBUG] Processing file {i+1}/{len(audio_paths)}: {audio_path}")
            
            if not os.path.exists(audio_path):
                print(f"[ERROR] File does not exist: {audio_path}")
                continue
            
            try:
                audio, sr = self.processor.load_audio(audio_path)
                audio = self.processor.normalize_amplitude(audio)
                features = self.processor.extract_simple_features(audio, sr)
                
                features_list.append(features)
                valid_labels.append(labels[i])
                
                print(f"[SUCCESS] Extracted features from {audio_path}, shape: {features.shape}")
                
            except Exception as e:
                print(f"[ERROR] processing {audio_path}: {str(e)}")
                continue
        
        if not features_list:
            raise ValueError("No features were successfully extracted!")
        
        features_array = np.array(features_list)
        print(f"[SUCCESS] Extracted features from {len(features_list)} files")
        print(f"[DEBUG] Features array shape: {features_array.shape}")
        
        return features_array, valid_labels
    
    def prepare_dataset(self, real_audio_dir: str, fake_audio_dir: str, max_samples_per_class: int = None):
        """Prepare dataset from audio directories."""
        print(f"[DEBUG] Preparing dataset...")
        print(f"[DEBUG] Real dir: {real_audio_dir}")
        print(f"[DEBUG] Fake dir: {fake_audio_dir}")
        
        # Get audio files
        real_files = [os.path.join(real_audio_dir, f) for f in os.listdir(real_audio_dir) 
                     if f.lower().endswith(('.wav', '.mp3', '.flac'))]
        fake_files = [os.path.join(fake_audio_dir, f) for f in os.listdir(fake_audio_dir) 
                     if f.lower().endswith(('.wav', '.mp3', '.flac'))]
        
        print(f"[DEBUG] Found {len(real_files)} real files, {len(fake_files)} fake files")
        
        # Limit samples if specified
        if max_samples_per_class:
            real_files = real_files[:max_samples_per_class]
            fake_files = fake_files[:max_samples_per_class]
        
        # Combine files and labels
        all_files = real_files + fake_files
        labels = ['REAL'] * len(real_files) + ['FAKE'] * len(fake_files)
        
        print(f"[DEBUG] Total files to process: {len(all_files)}")
        
        # Extract features
        features, valid_labels = self.extract_features_from_files(all_files, labels)
        
        # Encode labels
        from sklearn.preprocessing import LabelEncoder
        label_encoder = LabelEncoder()
        labels_encoded = label_encoder.fit_transform(valid_labels)
        
        print(f"[DEBUG] Label encoding: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")
        
        return features, labels_encoded, label_encoder
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        """Train and evaluate all models."""
        print(f"[DEBUG] Training models...")
        print(f"[DEBUG] Train set: {X_train.shape[0]} samples")
        print(f"[DEBUG] Test set: {X_test.shape[0]} samples")
        
        for model_name, model in self.models.items():
            print(f"\n[DEBUG] Training {model_name}...")
            
            # Train model
            model.fit(X_train, y_train)
            self.trained_models[model_name] = model
            
            # Evaluate
            y_pred = model.predict(X_test)
            
            metrics = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, average='weighted'),
                'recall': recall_score(y_test, y_pred, average='weighted'),
                'f1_score': f1_score(y_test, y_pred, average='weighted'),
                'classification_report': classification_report(y_test, y_pred)
            }
            
            self.evaluation_results[model_name] = metrics
            
            print(f"[SUCCESS] {model_name} results:")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  F1-Score: {metrics['f1_score']:.4f}")
        
        # Print comparison
        self.print_comparison()
    
    def print_comparison(self):
        """Print model comparison."""
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        comparison_data = []
        for model_name, metrics in self.evaluation_results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score']
            })
        
        df = pd.DataFrame(comparison_data)
        print(df.to_string(index=False, float_format='%.4f'))
        
        # Find best model
        best_model = max(comparison_data, key=lambda x: x['F1-Score'])
        print(f"\nBest performing model: {best_model['Model']} (F1-Score: {best_model['F1-Score']:.4f})")
    
    def save_models(self, save_dir: str, label_encoder):
        """Save trained models."""
        os.makedirs(save_dir, exist_ok=True)
        
        for model_name, model in self.trained_models.items():
            model_path = os.path.join(save_dir, f"{model_name.lower()}_model.joblib")
            joblib.dump(model, model_path)
            print(f"Saved {model_name} to {model_path}")
        
        # Save label encoder
        encoder_path = os.path.join(save_dir, "label_encoder.joblib")
        joblib.dump(label_encoder, encoder_path)
        
        # Save processor
        processor_path = os.path.join(save_dir, "simple_processor.joblib")
        joblib.dump(self.processor, processor_path)
        
        print(f"All models saved to {save_dir}")

def main():
    """Main function."""
    print("=== SIMPLE DEEPFAKE AUDIO DETECTOR ===")
    
    # Initialize trainer
    trainer = SimpleDeepfakeTrainer()
    
    # Dataset paths
    real_audio_dir = "data/raw/REAL"
    fake_audio_dir = "data/raw/FAKE"
    
    # Check directories
    if not os.path.exists(real_audio_dir) or not os.path.exists(fake_audio_dir):
        print(f"[ERROR] Dataset directories not found!")
        print(f"Please create: {real_audio_dir} and {fake_audio_dir}")
        return
    
    # Prepare dataset
    features, labels, label_encoder = trainer.prepare_dataset(
        real_audio_dir=real_audio_dir,
        fake_audio_dir=fake_audio_dir,
        max_samples_per_class=50
    )
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Train and evaluate
    trainer.train_and_evaluate(X_train, X_test, y_train, y_test)
    
    # Save models
    trainer.save_models("models", label_encoder)
    
    print("\n=== TRAINING COMPLETED SUCCESSFULLY ===")
    print("Models saved to 'models' directory")
    print("You can now run the web app!")

if __name__ == "__main__":
    main()
