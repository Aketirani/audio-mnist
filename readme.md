<h1 align="center">🗣️ Gender Recognition By Voice Analysis</h1>

<p align="center">
  Implementation of a voice classification model using acoustic features extracted from audio recordings and XGBoost.
</p>

<p align="center">
  <strong>Python · Signal Processing · Machine Learning</strong>
</p>

<p align="center">
  <img src="assets/gender.gif" alt="Voice classification animation" width="600" height="200" />
</p>

## 🔍 Overview

This project classifies voice recordings using statistical, pitch and spectral envelope features. The object-oriented application covers:

- **Data processing:** Audio preparation, feature extraction and label encoding.
- **Machine learning:** Data splitting, model tuning, training and prediction.
- **Data management:** Visualization and PostgreSQL integration.

## 📦 Installation

Install [Python](https://www.python.org/downloads/) and Git. Tested with Python 3.12.

```bash
git clone https://github.com/Aketirani/audio-mnist.git
cd audio-mnist
git switch main
python -m pip install -r requirements.txt
```

## 🚀 Execution

Run [run.py](run.py) to launch the GUI.

```bash
python run.py
```

Select the desired execution modes and click **Run** or **Stop**. Data, parameters, results and plots are available directly in the GUI.

Alternatively, launch the GUI with execution logging using [audio_mnist.sh](audio_mnist.sh) in Bash:

```bash
bash audio_mnist.sh
```

For command-line options, run `python -m src.audio_mnist --help`.

## 📂 Structure

```text
audio-mnist/
├── assets/                    # Images, icons, diagrams and flowchart source
├── audio/                     # Audio recordings and speaker metadata
├── config/                    # Configuration and model parameters
├── data/                      # Prepared, engineered and predicted datasets
├── docs/                      # Methodology and GUI documentation
├── logs/                      # Execution logs (generated at runtime)
├── plots/                     # Generated plots
├── results/                   # Model and experiment results
├── src/                       # Python source code
│   ├── data/                  # Data preparation and feature engineering
│   ├── models/                # Model training and prediction
│   ├── utilities/             # Visualization, database and setup
│   ├── audio_mnist.py         # AudioMNIST pipeline
│   └── gui.py                 # Graphical user interface
├── tests/                     # Unit tests
├── .gitattributes             # Git file attributes
├── .gitignore                 # Git ignore rules
├── .pre-commit-config.yaml    # Formatting and test hooks
├── audio_mnist.sh             # Shell launcher with logging
├── run.py                     # Main Python launcher
├── readme.md                  # Project documentation
└── requirements.txt           # Python dependencies
```

## 📊 Dataset

[AudioMNIST](https://github.com/soerenab/AudioMNIST) contains 30,000 recordings of spoken digits (0–9) from 60 speakers.

| File | Description |
| --- | --- |
| `audio/01/` – `audio/60/` | Audio recordings |
| `audio/audioMNIST_meta.txt` | Speaker metadata |
| `data/data_prepared.csv` | Extracted acoustic features |
| `data/data_engineered.csv` | Features with encoded labels |
| `data/data_predicted.csv` | Model predictions |

See the [plots](plots/) for feature distributions and correlations.

## 🧠 Methodology

See [Mathematical Formulation](docs/methodology.md) for feature extraction, speaker-level evaluation and XGBoost training.

### Feature Extraction

Audio is resampled to 8 kHz. An experiment comparing feature subsets selected 15 acoustic features as the smallest set maintaining comparable performance. Only these 15 features are extracted.

### Evaluation Pipeline

| Stage | Method |
| --- | --- |
| Data Splitting | Speaker-disjoint training, validation and test sets (80/10/10) |
| Feature Engineering | Gender encoding and feature visualization |
| Model Tuning | Five-fold stratified group cross-validation |
| Model Training | XGBoost with early stopping and validation-based threshold selection |
| Model Prediction | Classification of recordings from unseen speakers |

## 🔁 Flowchart

<p align="center">
  <img src="assets/flowchart.svg" alt="AudioMNIST application flowchart" width="650" height="650" />
</p>

## 📈 Results

### Learning Curve

<p align="center">
  <img src="plots/model_accuracy.png" alt="Training and validation accuracy" width="600" />
</p>

### Confusion Matrix

<p align="center">
  <img src="plots/confusion_matrix.png" alt="Model prediction confusion matrix" width="550" height="450" />
</p>

Evaluation on 3,000 recordings from six unseen speakers:

| Metric | Score |
| --- | ---: |
| Recording accuracy | 99.13% |
| Balanced accuracy | 98.76% |
| Speaker accuracy | 100.00% |

## 💡 Conclusion

The combination of statistical, pitch and spectral envelope features with XGBoost achieves 99.13% recording accuracy and 98.76% balanced accuracy.
