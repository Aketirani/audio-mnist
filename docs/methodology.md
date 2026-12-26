# Mathematical Formulation

## Acoustic Features

Audio is resampled to 8 kHz. The time-domain features are the minimum, maximum and excess kurtosis of the waveform padded to one second. For samples $x_n$ with mean $\mu$ and standard deviation $\sigma$, excess kurtosis is $\kappa=\frac{1}{N}\sum_n((x_n-\mu)/\sigma)^4-3$. Frequency-domain features are the median and skewness of the magnitude of the discrete Fourier transform $X_k=\sum_{n=0}^{N-1}x_n e^{-2\pi i kn/N}$.

YIN estimates fundamental frequency on short frames of trimmed speech. Pitch median and standard deviation summarize energy-selected frames. The spectral envelope is represented by five MFCC means (coefficients 2, 5, 7, 11 and 12) and three MFCC standard deviations (coefficients 4, 7 and 8).

## Feature Selection

An initial experiment extracted 52 acoustic features, retaining 49 after constant and highly correlated features were removed. Features were ranked by total XGBoost split gain independently within each training fold.

| Features | CV balanced accuracy | Validation accuracy | Validation balanced accuracy |
| ---: | ---: | ---: | ---: |
| 10 | 95.54% | 95.43% | 97.18% |
| **15** | **95.66%** | **96.60%** | **97.00%** |
| 20 | 95.53% | 96.17% | 97.06% |
| 25 | 95.57% | 96.23% | 97.10% |
| 49 | 95.56% | 96.23% | 97.10% |

The smallest subset within 0.25 percentage points of the 49-feature reference on all three metrics, without reducing validation speaker accuracy, was selected. All subsets achieved 100% validation speaker accuracy. The 15-feature subset was then evaluated on held-out test speakers, achieving 99.13% recording accuracy, 98.76% balanced accuracy and 100% speaker accuracy.

The final implementation extracts the selected 15 features directly. The original comparison is retained in the repository [history](https://github.com/Aketirani/audio-mnist/tree/ea521147cc0974888d51fb633cb14c2a62b3a431).

## Speaker-Level Evaluation

Stratify speakers by gender into 80% training, 10% validation and 10% test sets. Each speaker belongs to exactly one set.

## XGBoost

Binary logistic classification combines additive decision trees. Hyperparameters for the fixed 15-feature subset are selected using five-fold stratified group cross-validation. Balanced accuracy is the mean of class recalls. Class weights are tuned within cross-validation. The final model is fitted on training recordings with early stopping after 20 rounds without validation log-loss improvement. The decision threshold is selected from 0.10 to 0.90 in increments of 0.01 by maximizing validation balanced accuracy, with ties resolved toward 0.5.

## Prediction

Evaluate held-out speakers using accuracy, balanced accuracy, precision, recall and F1. Speaker-level predictions use majority voting, with ties assigned to class 1. Save the trained model in native JSON format with its dataset split signature and validation-selected decision threshold.
