# Deepfake Detection in the Frequency Domain

Detecting AI-generated faces using hand-engineered spectral features and classical machine learning, instead of a black-box CNN. Every feature is inspectable, every decision explainable.

## The Idea

GAN-generated images carry systematic fingerprints in their frequency spectrum, introduced by the upsampling operations in the generator. This project asks a simple question: can a compact set of frequency-domain features, fed to a classical model, detect StyleGAN faces at rates meaningfully above chance, while remaining fully interpretable?

## Method

Each image is converted to grayscale and passed through a 2D FFT, from which 72 features are extracted:

• 64-bin radial profile of the Fourier magnitude spectrum
• Spectral slope
• Band energies
• High-pass statistics
• GAN peak deviation

Models compared: XGBoost (CV accuracy 0.657), Random Forest, and SVM. The final model is a tuned SVM, RBF kernel, C=10, inside a StandardScaler pipeline.

## Data
Dataset: 140k Real and Fake Faces by xhlulu on Kaggle, StyleGAN-generated fakes
https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces

• 10,000 training images sampled from train.csv
• 2,000 test images sampled from test.csv, fully disjoint from the training set
• The test set was never used for tuning. Each model was evaluated on it exactly once.

## Results

• Final model: 69.35% accuracy on 2,000 unseen images
• Confusion matrix: 691 correct real, 309 fake missed, 304 real missed, 696 correct fake
• Chance baseline is 50%, so the model recovers roughly 19 honest points above random, with a model you can read in one line

The centerpiece is the fingerprint plot: the difference between mean radial spectra of real vs fake faces. The differences are small but systematic, averaged over 10,000 images per class, which is exactly why a simple model can exploit them.

## A Documented Dead End

Color-channel features, per-channel high-pass statistics, energy ratios and cross-channel correlations, improved cross-validation scores but transferred to 69.05% on the held-out set, no gain over the grayscale-only features. StyleGAN appears to patch channel coordination. Reported here because negative results matter.

## Repository Contents

• deepfake-frequency-analysis.ipynb: full pipeline, feature extraction, experiments, evaluation, and a live prediction demo

## Reproducing

The notebook runs on Kaggle. Attach the dataset above, and the trained model, saved separately as a private Kaggle dataset, loads as a notebook input.

## Future Work

• Extending detection beyond the StyleGAN family of generators
• Evaluating robustness against compression and resizing

## Stack

Python, NumPy, pandas, scikit-learn, XGBoost, Matplotlib
