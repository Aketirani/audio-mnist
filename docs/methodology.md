# Mathematical Formulation

## Acoustic Features

Audio is resampled to 8 kHz and padded to one second. For samples $x_n$, the mean is $\mu=\frac{1}{N}\sum_n x_n$ and the standard deviation is $\sigma=\sqrt{\frac{1}{N}\sum_n(x_n-\mu)^2}$. The discrete Fourier transform is $X_k=\sum_{n=0}^{N-1}x_n e^{-2\pi i kn/N}$. Spectral centroid is the magnitude-weighted mean frequency.

## Speaker-Level Evaluation

Stratify speakers by gender into 80% training, 10% validation and 10% test sets. Remove constant features and features with absolute Pearson correlation above the configured threshold using training data only. Apply the retained columns to validation and test data.

## XGBoost

Binary logistic classification combines additive decision trees. Hyperparameters are selected using three-fold stratified group cross-validation, with feature selection fitted inside each fold. Balanced accuracy is the mean of class recalls. The final model is fitted on training recordings and monitored on validation recordings.

## Prediction

Evaluate held-out speakers using accuracy, balanced accuracy, precision, recall and F1. Speaker-level predictions use majority voting, with ties assigned to class 1. Save the trained model in native JSON format with its dataset split signature.
