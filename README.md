# A Spectrogram-Based Machine Learning Approach for Detecting Deepfake Audio

## Project Overview

This project explores machine-learning-based detection of AI-generated or manipulated audio. It processes an audio recording, extracts numerical features from the signal, and classifies the recording as **REAL** or **FAKE**.

The project includes a training pipeline for comparing three ensemble-based machine learning algorithms—Random Forest, Gradient Boosting, and XGBoost—and a Streamlit web application. The current web application loads the trained XGBoost model to make predictions on uploaded audio.

> **Implementation note:** The current training and web-app prediction pipelines use statistical and FFT-based spectral features extracted by `src/simple_audio.py`. The repository also contains a Mel-spectrogram feature extraction module in `src/features.py`, but that module is not connected to the current model-training or prediction pipeline. The current implementation does not use a CNN.

## Objectives

- Explore machine-learning methods for distinguishing genuine audio from AI-generated or spoofed audio.
- Preprocess audio recordings and extract useful numerical signal features.
- Train and compare Random Forest, Gradient Boosting, and XGBoost classifiers.
- Provide a simple interface for uploading audio and viewing a REAL/FAKE prediction.

## How the System Works

```text
Audio Dataset / Uploaded Audio
             |
             v
       Audio Loading
             |
             v
   Mono Conversion (if needed)
             |
             v
    Resampling to 16 kHz
             |
             v
     Amplitude Normalization
             |
             v
       Feature Extraction
             |
             v
     Machine Learning Models
   Random Forest | Gradient Boosting | XGBoost
             |
             v
      REAL / FAKE Prediction
```

### 1. Audio Input

For model training, the training script reads audio files from separate folders for genuine and fake recordings. The Streamlit application allows a user to upload an audio file for classification.

### 2. Audio Preprocessing

The `SimpleAudioProcessor` component:

- Loads the audio file.
- Converts stereo audio to mono when required.
- Resamples the signal to 16,000 Hz when its sample rate differs.
- Normalizes the audio amplitude.

### 3. Feature Extraction

The current training and prediction pipeline extracts a compact feature vector containing:

- Mean, standard deviation, maximum, and minimum amplitude.
- Median and 25th/75th percentile amplitude values.
- Zero-crossing rate.
- Root mean square (RMS) energy.
- Spectral centroid.
- Spectral rolloff.

These features are calculated in `src/simple_audio.py` using NumPy operations, including an FFT for spectral measurements.

The separate `src/features.py` module contains Mel-spectrogram-related feature extraction and visualization functions. However, it is not used by the current `train.py` and Streamlit prediction flow.

### 4. Model Training and Evaluation

The `train.py` script trains and evaluates three separate ensemble-based classifiers:

1. **Random Forest** – combines predictions from multiple decision trees.
2. **Gradient Boosting** – builds a sequence of decision trees, with each stage improving on the previous model.
3. **XGBoost** – uses an optimized gradient-boosting approach.

The script splits the extracted dataset into training and test sets using an 80:20 split and evaluates each model using accuracy, precision, recall, and F1-score. It prints a comparison of the model results and saves the trained models and label encoder in the `models/` directory.

The three algorithms are trained as separate models; they are not combined into a single voting or stacked ensemble. The current Streamlit application uses the saved XGBoost model for its prediction.

### 5. Prediction and Web Interface

The Streamlit application (`app/app.py`):

- Accepts an audio file upload (WAV, MP3, or FLAC as listed by the interface).
- Loads the saved XGBoost model and label encoder.
- Preprocesses the uploaded audio and extracts the same simple feature vector used by the training pipeline.
- Predicts whether the audio is **REAL** or **FAKE**.
- Displays the predicted class and the model's maximum class probability as a confidence value.
- Displays audio visualizations, including waveform and frequency-spectrum views.

The application uses the XGBoost model saved as `models/xgboost_model.joblib`.

## Project Structure

```text
4 project/
├── app/
│   └── app.py                    # Streamlit user interface and prediction pipeline
├── models/
│   ├── feature_extractor.joblib  # Saved feature-related object
│   ├── gradientboosting_model.joblib
│   ├── randomforest_model.joblib
│   ├── xgboost_model.joblib      # Model loaded by the Streamlit application
│   ├── label_encoder.joblib
│   └── simple_processor.joblib
├── src/
│   ├── preprocessing.py          # Audio preprocessing utilities
│   ├── features.py               # Mel-spectrogram feature extraction utilities
│   ├── simple_audio.py           # Features used by the current training/app pipeline
│   └── utils.py                  # Dataset and supporting utilities
├── train.py                      # Trains and evaluates the three classifiers
├── requirements.txt              # Python dependencies
├── QUICKSTART.md                 # Quick-start instructions
└── README.md                     # Project documentation
```

The training audio dataset is not included in this project archive. You must provide your own dataset in the folder structure described below before running the training script.

## Requirements

- Python 3.9 or later
- The packages listed in `requirements.txt`
- A labelled audio dataset containing genuine and fake recordings

## Installation

1. Extract the project ZIP file and open a terminal in the project directory.
2. Create and activate a virtual environment (recommended):

   **Windows**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

   **macOS/Linux**
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Prepare the Dataset

The training script expects the following directory names (uppercase):

```text
4 project/
└── data/
    └── raw/
        ├── REAL/
        │   ├── real_audio_1.wav
        │   └── ...
        └── FAKE/
            ├── fake_audio_1.wav
            └── ...
```

Place genuine recordings in `data/raw/REAL/` and fake or deepfake recordings in `data/raw/FAKE/`. The training script searches for files with `.wav`, `.mp3`, and `.flac` extensions. Ensure that the audio files can be read by the installed audio libraries.

**Note:** The current training script limits the dataset to the first 50 files found in each class (`max_samples_per_class=50`). Modify that argument in `train.py` if you intend to use a different number of files.

## Train the Models

Run:

```bash
python train.py
```

The script will:

1. Load audio files from the REAL and FAKE folders.
2. Normalize the audio and extract the simple statistical and spectral features.
3. Encode the class labels and split the data into training and test sets.
4. Train and evaluate Random Forest, Gradient Boosting, and XGBoost separately.
5. Print the evaluation metrics and save the trained models and label encoder in `models/`.

The training script uses a test size of 20% and a random state of 42. Model performance depends on the dataset and the resulting evaluation; no fixed accuracy is guaranteed.

## Run the Streamlit Application

After the saved XGBoost model and label encoder are available, run:

```bash
streamlit run app/app.py
```

Open the local URL displayed in the terminal (usually `http://localhost:8501`). Upload an audio recording and review the REAL/FAKE classification and confidence value shown by the application.

## Main Technologies

- **Python** – project implementation.
- **NumPy** – numerical operations and feature calculations.
- **SoundFile** – audio file loading in the current simple audio pipeline.
- **Scikit-learn** – Random Forest, Gradient Boosting, data splitting, label encoding, and evaluation metrics.
- **XGBoost** – gradient-boosting classifier used by the web application.
- **Streamlit** – interactive web interface.
- **Librosa and SciPy** – included in the project dependencies and used by the additional audio-processing/feature modules.

## Limitations and Notes

- The current training and prediction pipeline uses the simple statistical and FFT-based features in `src/simple_audio.py`; it does not feed Mel-spectrogram images into a CNN.
- The Mel-spectrogram implementation in `src/features.py` is a separate module and is not integrated into the current training and app pipeline.
- The training script evaluates the models on a held-out split of the supplied dataset. Results may vary with dataset size, class balance, recording quality, and the source of the audio.
- The Streamlit application loads XGBoost specifically. Training the models does not automatically make the app select the best-performing model; it loads the saved XGBoost file.
- A displayed confidence value is the maximum predicted class probability from the XGBoost classifier. It should not be interpreted as a guarantee that a prediction is correct.

## Purpose

This project was developed for academic and educational purposes to study audio signal features and ensemble-based machine learning techniques for deepfake audio detection. It demonstrates a workflow for training classifiers and presenting audio classification results through a web interface.
