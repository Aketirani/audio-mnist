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

- **Data processing:** Audio preparation, feature extraction and feature selection.
- **Machine learning:** Data splitting, model tuning, training and prediction.
- **Data management:** Visualization and optional PostgreSQL integration.

## 📦 Installation

Install [Python](https://www.python.org/downloads/) and Git. Tested with Python 3.12.

### Clone Repository

In a terminal, navigate to the desired parent folder and run:

```bash
git clone https://github.com/Aketirani/audio-mnist.git
cd audio-mnist
git switch main
python -m pip install -r requirements.txt
```

### Update Repository

Close the GUI and run from the project directory:

```bash
git switch main
git pull --ff-only
python -m pip install -r requirements.txt
```

## 🚀 Execution

Run [run.py](run.py) to launch the GUI.

```bash
python run.py
```

### Execution Modes

| Mode | Description |
| --- | --- |
| Data Preparation | Extract features from audio recordings |
| Feature Engineering | Select features for model training |
| Data Splitting | Split data into training, validation and test sets |
| Model Tuning | Find optimal model parameters |
| Model Training | Train and save the XGBoost model |
| Model Prediction | Evaluate the model on the test set |
| Save to PostgreSQL | Replace configured PostgreSQL tables with generated datasets |

Select the desired modes and click **Run** to start or **Stop** to cancel. Existing datasets can be reused.

### Project Resources

| Resource | Description |
| --- | --- |
| Data | View dataset descriptions |
| Parameters | View and modify parameters |
| Results | View experiment results |
| Plots | View generated plots |

For command-line execution, run `python -m src.audio_mnist --help` to view the available options.

## 📂 Structure

```text
audio-mnist/
├── assets/                  # Images, icons, diagrams and flowchart source
├── audio/                   # Audio recordings and speaker metadata
├── config/                  # Configuration and model parameters
├── data/                    # Prepared, engineered and predicted datasets
├── docs/                    # Methodology and GUI documentation
├── logs/                    # Execution logs (generated at runtime)
├── plots/                   # Generated plots
├── results/                 # Model and experiment results
├── src/                     # Python source code
│   ├── audio_mnist.py       # AudioMNIST pipeline
│   ├── gui.py               # Graphical user interface
│   └── ...                  # Supporting modules
├── tests/                   # Unit tests
├── .gitattributes           # Git file attributes
├── .gitignore               # Git ignore rules
├── .pre-commit-config.yaml   # Formatting and test hooks
├── audio_mnist.sh           # Shell launcher with logging
├── run.py                   # Main Python launcher
├── readme.md                # Project documentation
└── requirements.txt         # Python dependencies
```

## 📊 Dataset

[AudioMNIST](https://github.com/soerenab/AudioMNIST) contains 30,000 recordings of spoken digits (0–9) from 60 speakers.

| File | Description |
| --- | --- |
| `audio/01/` – `audio/60/` | Audio recordings |
| `audio/audioMNIST_meta.txt` | Speaker metadata |
| `data/data_prepared.csv` | Extracted acoustic features |
| `data/data_engineered.csv` | Selected features |
| `data/data_predicted.csv` | Model predictions |

See the [plots](plots/) for feature distributions and correlations.

## 🧠 Methodology

See [Mathematical Formulation](docs/methodology.md) for feature extraction, speaker-level evaluation and XGBoost training.

### Feature Extraction

Recordings are resampled to 8 kHz and padded to one second. Statistical features are extracted from the time and frequency domains. Pitch, spectral bandwidth, roll-off and 13 MFCC means and standard deviations are extracted from unpadded speech.

### Model Training

<p align="center">
  <img src="assets/classification.svg" alt="Voice classification pipeline" width="650" height="150" />
</p>

### Evaluation Pipeline

<p align="center">
  <img src="assets/methodology.svg" alt="Speaker-level evaluation pipeline" width="600" height="500" />
</p>

- **Data Splitting:** Stratify by gender at speaker level, keeping all recordings of each speaker in one subset.
- **Feature Engineering:** Remove constant and highly correlated features using training data only. XGBoost does not require feature normalization.
- **Model Tuning:** Use five-fold stratified group cross-validation with feature selection fitted independently in each fold and balanced accuracy as the scoring metric. Tune class weights alongside tree parameters.
- **Model Training:** Train XGBoost with the selected features and tuned parameters, apply early stopping on validation log loss, select a decision threshold using validation balanced accuracy and save the model in native JSON format.
- **Model Prediction:** Evaluate unseen test speakers using recording accuracy, balanced accuracy, precision, recall, F1-score and speaker-level accuracy.

## 🔁 Flowchart

<p align="center">
  <img src="assets/flowchart.svg" alt="AudioMNIST application flowchart" width="650" height="650" />
</p>

## 📈 Results

### Model Training

<p align="center">
  <img src="plots/model_accuracy.png" alt="Model training and validation accuracy" width="600" height="450" />
</p>

### Model Prediction

<p align="center">
  <img src="plots/confusion_matrix.png" alt="Model prediction confusion matrix" width="550" height="450" />
</p>

Evaluation on 3,000 recordings from six unseen speakers:

| Metric | Score |
| --- | ---: |
| Recording accuracy | 99.03% |
| Balanced accuracy | 99.18% |
| Speaker accuracy | 100.00% |

## 💡 Conclusion

The combination of statistical, pitch and spectral envelope features with XGBoost achieves 99.03% recording accuracy and 99.18% balanced accuracy, correctly classifying all six unseen test speakers.
