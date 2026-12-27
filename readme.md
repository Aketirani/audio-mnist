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

<table>
  <thead>
    <tr><th align="left">File</th><th align="left">Description</th></tr>
  </thead>
  <tbody>
    <tr><td><code>audio/01/</code> – <code>audio/60/</code></td><td>Audio recordings</td></tr>
  </tbody>
  <tbody>
    <tr><td><code>audio/audioMNIST_meta.txt</code></td><td>Speaker metadata</td></tr>
  </tbody>
  <tbody>
    <tr><td><code>data/data_prepared.csv</code></td><td>Extracted acoustic features</td></tr>
  </tbody>
  <tbody>
    <tr><td><code>data/data_engineered.csv</code></td><td>Features with encoded labels</td></tr>
  </tbody>
  <tbody>
    <tr><td><code>data/data_predicted.csv</code></td><td>Model predictions</td></tr>
  </tbody>
</table>

See the [plots](plots/) for feature distributions and correlations.

## 🧠 Methodology

See [Mathematical Formulation](docs/methodology.md) for feature extraction, speaker-level evaluation and XGBoost training.

### Feature Extraction

Audio is resampled to 8 kHz. An experiment comparing feature subsets selected 15 acoustic features as the smallest set maintaining comparable performance. Only these 15 features are extracted.

### Evaluation Pipeline

<table>
  <thead>
    <tr><th align="left">Stage</th><th align="left">Method</th></tr>
  </thead>
  <tbody>
    <tr><td>Data Preparation</td><td>Audio resampling and acoustic feature extraction</td></tr>
  </tbody>
  <tbody>
    <tr><td>Feature Engineering</td><td>Gender encoding and feature visualization</td></tr>
  </tbody>
  <tbody>
    <tr><td>Data Splitting</td><td>Speaker-disjoint training, validation and test sets (80/10/10)</td></tr>
  </tbody>
  <tbody>
    <tr><td>Cross-Validation and Model Tuning</td><td>Five-fold stratified group cross-validation</td></tr>
  </tbody>
  <tbody>
    <tr><td>Model Training</td><td>XGBoost with early stopping and validation-based threshold selection</td></tr>
  </tbody>
  <tbody>
    <tr><td>Model Prediction</td><td>Classification of recordings from unseen speakers</td></tr>
  </tbody>
  <tbody>
    <tr><td>Save to PostgreSQL</td><td>Save prepared, engineered and predicted datasets to PostgreSQL</td></tr>
  </tbody>
</table>

## 🔁 Flowchart

<p align="center">
  <img src="assets/flowchart.svg?v=2" alt="AudioMNIST application flowchart" width="650" height="650" />
</p>

## 📈 Results

<table>
  <tbody>
    <tr>
      <td align="center" valign="top">
        <strong>Feature Distributions</strong><br />
        <a href="plots/column_distribution.png"><img src="plots/column_distribution.png" alt="Feature Distributions" width="350" /></a>
      </td>
      <td align="center" valign="top">
        <strong>Feature Box Plots</strong><br />
        <a href="plots/column_box.png"><img src="plots/column_box.png" alt="Feature Box Plots" width="350" /></a>
      </td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td align="center" valign="top">
        <strong>Correlation Matrix</strong><br />
        <a href="plots/correlation_matrix.png"><img src="plots/correlation_matrix.png" alt="Correlation Matrix" width="350" /></a>
      </td>
      <td align="center" valign="top">
        <strong>Feature Importance</strong><br />
        <a href="plots/feature_importance.png"><img src="plots/feature_importance.png" alt="Feature Importance" width="350" /></a>
      </td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td align="center" valign="top">
        <strong>Model Accuracy</strong><br />
        <a href="plots/model_accuracy.png"><img src="plots/model_accuracy.png" alt="Model Accuracy" width="350" /></a>
      </td>
      <td align="center" valign="top">
        <strong>Model Loss</strong><br />
        <a href="plots/model_loss.png"><img src="plots/model_loss.png" alt="Model Loss" width="350" /></a>
      </td>
    </tr>
  </tbody>
  <tbody>
    <tr>
      <td align="center" valign="top">
        <strong>Confusion Matrix</strong><br />
        <a href="plots/confusion_matrix.png"><img src="plots/confusion_matrix.png" alt="Confusion Matrix" width="350" /></a>
      </td>
      <td align="center" valign="top">
        <strong>SHAP Summary</strong><br />
        <a href="plots/shapley_summary.png"><img src="plots/shapley_summary.png" alt="SHAP Summary" width="350" /></a>
      </td>
    </tr>
  </tbody>
</table>

Evaluation on 3,000 recordings from six unseen speakers:

<table>
  <thead>
    <tr><th align="left">Metric</th><th align="right">Score</th></tr>
  </thead>
  <tbody>
    <tr><td>Recording accuracy</td><td align="right">99.13%</td></tr>
  </tbody>
  <tbody>
    <tr><td>Balanced accuracy</td><td align="right">98.76%</td></tr>
  </tbody>
  <tbody>
    <tr><td>Speaker accuracy</td><td align="right">100.00%</td></tr>
  </tbody>
</table>

## 💡 Conclusion

The combination of statistical, pitch and spectral envelope features with XGBoost achieves 99.13% recording accuracy and 98.76% balanced accuracy.
