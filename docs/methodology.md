# Mathematical Formulation

## Acoustic Features

Audio is resampled to 8 kHz and padded to one second. For samples $x_n$, the mean is $\mu=\frac{1}{N}\sum_n x_n$ and the standard deviation is $\sigma=\sqrt{\frac{1}{N}\sum_n(x_n-\mu)^2}$. The discrete Fourier transform is $X_k=\sum_{n=0}^{N-1}x_n e^{-2\pi i kn/N}$. Spectral centroid is the magnitude-weighted mean frequency. YIN estimates fundamental frequency on short frames of trimmed speech. Pitch median and standard deviation summarize energy-selected frames. Spectral bandwidth, roll-off and the mean and standard deviation of 13 mel-frequency cepstral coefficients describe the spectral envelope.

## Speaker-Level Evaluation

Stratify speakers by gender into 80% training, 10% validation and 10% test sets. Remove constant features and features with absolute Pearson correlation above the configured threshold. Rank the remaining features by total XGBoost split gain and retain the configured number (15 by default). Fit the selection on training speakers and apply the retained columns to validation and test data.

## XGBoost

Binary logistic classification combines additive decision trees. Hyperparameters are selected using five-fold stratified group cross-validation, with feature selection fitted inside each fold. Balanced accuracy is the mean of class recalls. Class weights are tuned within cross-validation. The final model is fitted on training recordings with early stopping after 20 rounds without validation log-loss improvement. The decision threshold is selected from 0.10 to 0.90 in increments of 0.01 by maximizing validation balanced accuracy, with ties resolved toward 0.5.

## Prediction

Evaluate held-out speakers using accuracy, balanced accuracy, precision, recall and F1. Speaker-level predictions use majority voting, with ties assigned to class 1. Save the trained model in native JSON format with its dataset split signature and validation-selected decision threshold.
