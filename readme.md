# Gender Recognition By Voice Analysis 🗣️🎙️

## 🔍 Overview

Gender classification using acoustic features extracted from voice recordings and an XGBoost classifier. The object-oriented Python application includes data preparation, feature engineering, model tuning, training and prediction.

<p align="center">
  <img src="assets/gender.gif" alt="Voice classification" width="500">
</p>

## 📦 Installation

Install Python 3.12 and run the following in a terminal:

```bash
git clone https://github.com/Aketirani/audio-mnist.git
cd audio-mnist
python -m pip install -r requirements.txt
```

To update an existing clone, run `git switch main` and `git pull --ff-only` from the repository root.

## ▶️ Execution

```bash
python gui.py
```

Select the stages to execute in the GUI. Previously generated data can be reused to skip costly stages.

| Stage | CLI Option | Description |
|---|---|---|
| Data Preparation | `-d` | Extract features from audio recordings |
| Feature Engineering | `-f` | Select features using training data |
| Data Splitting | `-s` | Split into training, validation and test sets |
| Model Tuning | `-u` | Search hyperparameters |
| Model Training | `-t` | Train and save the XGBoost model |
| Model Prediction | `-p` | Evaluate the saved model on the test set |
| Save to PostgreSQL | `-q` | Export CSV files to configured tables (replaces tables) |

Alternatively, run `python audio_mnist.py` for the full pipeline without PostgreSQL. Pass `true` or `false` to any stage option to override its default. For example, to train and predict using existing engineered data, skipping tuning:

```bash
python audio_mnist.py -d false -f false -u false
```

Use [configuration](config/config.yaml) and [model parameters](parameters/model_parameters.yaml) to customize execution. Configure [PostgreSQL](config/postgres.yaml) only if needed. Run Data Preparation, Feature Engineering and Model Training again to migrate the historical artifacts or after changing the split settings.

## 📂 Structure

```
audio-mnist/
├── assets/                  # Images, GIFs and diagrams
├── audio/                   # Audio recordings and speaker metadata
├── config/                  # Configuration
├── data/                    # Prepared, engineered and predicted datasets
├── html/                    # Data profiling report
├── logs/                    # Execution logs
├── parameters/              # Model parameters
├── plots/                   # Generated plots
├── results/                 # Model and experiment results
├── src/                     # Python classes
├── tests/                   # Unit tests
├── text/                    # GUI documentation
├── .gitattributes           # Git file attributes
├── .gitignore               # Git ignore rules
├── .pre-commit-config.yaml  # Formatting and test hooks
├── audio_mnist.py           # Main pipeline
├── audio_mnist.sh           # Shell launcher with logging
├── gui.py                   # Graphical user interface
├── readme.md                # Project documentation
└── requirements.txt         # Python dependencies
```

## 📊 Dataset

[AudioMNIST](https://github.com/soerenab/AudioMNIST) contains 30,000 recordings of spoken digits (0–9) from 60 speakers. Recordings are resampled to 8 kHz and padded to one second.

The [profiling report](html/profiling_report.html) contains descriptive statistics and feature distributions.

## 🧠 Methodology

| Step | Method |
|---|---|
| Feature Extraction | Time-domain statistics, FFT statistics, zero-crossing rate, entropy, spectral flatness and centroid |
| Feature Selection | Constant and highly correlated features (Pearson correlation) |
| Data Splitting | 80% training, 10% validation, 10% test; speaker-disjoint for newly prepared data |
| Classification | XGBoost binary classifier |
| Evaluation | Accuracy, confusion matrix, feature importance and SHAP |

## 🔁 Flowchart

<p align="center">
  <img src="assets/flowchart.svg" alt="Application flowchart" width="650">
</p>

## 🎯 Results

The original experiment achieved **97.87% test accuracy** using a recording-level split. The following plots are from that experiment. Speaker-disjoint results have not yet been regenerated.

<p align="center">
  <img src="plots/model_accuracy.png" alt="Model accuracy" width="450">
  <img src="plots/confusion_matrix.png" alt="Confusion matrix" width="450">
</p>

<p align="center">
  <img src="plots/feature_importance.png" alt="Feature importance" width="450">
  <img src="plots/shapley_summary.png" alt="SHAP summary" width="450">
</p>

## 💡 Conclusion

Acoustic features can provide useful signals for voice classification. Evaluation on unseen speakers is needed to measure generalization beyond the original recording-level experiment.
