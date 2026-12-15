# Deepfake Audio Detector – Quick Start

## 1. Install the Requirements

Open a terminal in the project folder and run:

```bash
pip install -r requirements.txt
```

## 2. Add the Audio Dataset

Create these folders and add your audio files:

```text
data/
└── raw/
    ├── REAL/
    └── FAKE/
```

- Add genuine audio files to `REAL`.
- Add fake or deepfake audio files to `FAKE`.
- Supported formats: `.wav`, `.mp3`, and `.flac`.

The training script uses up to 50 files from each folder by default.

## 3. Train the Models

Run:

```bash
python train.py
```

The script trains and evaluates Random Forest, Gradient Boosting, and XGBoost models. It saves the trained models and label encoder in the `models/` folder.

## 4. Start the Application

Run:

```bash
streamlit run app/app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`). Upload an audio file to see whether it is classified as **REAL** or **FAKE**, along with its confidence score.

**Note:** If the model files are not found, run `python train.py` before starting the application.
