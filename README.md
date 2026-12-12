# Self-Adapting Models for Extreme Data Drift Detection

Models are usually trained on static datasets and then deployed into environments that keep changing. When the statistical properties of the input data shift over time - data drift - a model's accuracy decays. Drift can be gradual, or sudden, as in an economic crash, a climate anomaly, or a pandemic.

This project aims at models that do more than detect drift: they should adapt themselves, in real time and without human intervention, and keep performing when drift is extreme.

## Current state

The notebook in this repo (`next-paper.ipynb`) is the first step toward that goal: a baseline classifier on a real medical dataset. It does **not** yet implement drift detection or self-adaptation. That is the work ahead; what is here now is the baseline the drift work will be measured against.

## What the notebook does

It trains a Random Forest classifier to predict lung cancer from the Kaggle "survey lung cancer" dataset: 16 columns (gender, age, smoking, yellow fingers, anxiety, peer pressure, chronic disease, fatigue, allergy, wheezing, alcohol consumption, coughing, shortness of breath, swallowing difficulty, chest pain, and the lung-cancer label), with no missing values.

Steps:

1. Label-encode the categorical columns (gender and the yes/no target).
2. Split 80/20 with `random_state=42` and standardize features with `StandardScaler`.
3. Train a `RandomForestClassifier(random_state=42)`.
4. Evaluate with a confusion matrix, classification report, accuracy, ROC curve, feature importance, and distribution/pair plots.

## Results (from the executed notebook)

On the 62-patient held-out test set:

- Accuracy: 0.97
- ROC AUC: 0.96
- Confusion matrix: [[1, 1], [1, 59]] (rows: actual No/Yes, columns: predicted No/Yes)
- Macro-average F1: 0.74

Read the headline numbers with care: 60 of the 62 test patients have lung cancer, so a model that always predicted "Yes" would already score about 0.97 accuracy. The honest signal is the macro-average F1 of 0.74 and the fact that only 1 of the 2 cancer-free patients was caught. This is a small, imbalanced demo dataset, not a clinical result.

Feature importance is dominated by age (about 0.19), followed by alcohol consumption, allergy, and peer pressure.

## How to run

1. Get the dataset from Kaggle ("survey lung cancer") and place it at `/kaggle/input/lung-cancer/survey lung cancer.csv`, or edit the path in the data-loading cell.
2. Use Python 3.10 or newer and install the dependencies with `pip install -r requirements.txt`.
3. Open `next-paper.ipynb` and run all cells.

## Roadmap

- Add a drift-detection layer (for example, distribution-shift tests on incoming batches) and a self-adaptation step that retrains or reweights when drift is detected.
- Evaluate the adapted model against this baseline on shifted data, not only on a random split.

## License

MIT - see [LICENSE](LICENSE).
