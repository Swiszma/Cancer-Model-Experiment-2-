# Cancer-Model-Experiment-2
A Machine Learning Model to diagnose breast tumors as either Malignant (1) or Benign (0).


# A Comparative Study of KNN to Logistic Regression (and SVM), on the Breast Cancer Diagnosis

## Overview & Clinical Objective
The goal of this project was to build a Machine Learning pipeline capable of diagnosing breast cancer tumors (Malignant vs. Benign) using the 30-feature Wisconsin Breast Cancer Dataset. Because this is an oncology use-case, the primary metric for success was Recall (0 False Negatives). Sending a healthy patient for a biopsy (False Positive) is an acceptable safety measure; sending a cancer patient home with a clean bill of health is a fatal algorithmic failure.

## The Benchmark: Logistic Regression vs. SVM
Before introducing K-Nearest Neighbors (KNN), I established a baseline using two distinct mathematical philosophies:

- The Champion - Logistic Regression: By utilizing the L1 (Lasso) Penalty and class_weight='balanced', the algorithm mathematically deleted 28 noisy features. Relying solely on perimeter_worst and concave points_worst, it achieved 100% Recall (0 Missed Cancers) with only 5 False Positives at the default 50% threshold.
- The Challenger - SVM: Using an RBF Kernel and GridSearchCV, the SVM drew a highly strict, non-linear 3D boundary. While it achieved an incredibly high Precision (only 1 False Positive), it was too rigid for the medical domain, resulting in 2 False Negatives (Missed Cancers).

## The KNN Experiments & Failed Hypotheses
To see if a distance-based, "Instance-Learner" could beat the Logistic Regression champion, I ran KNN through a gauntlet of three rigorous experiments.

### Experiment A: The Curse of Dimensionality (30 Features vs. 2 Features)
Hypothesis: Because KNN relies on a mathematical "tape measure" (Euclidean distance), I hypothesized that 30 features would dilute the distance calculations (from SVM experiment). I theorized that isolating the 2 "Golden Features" discovered by Logistic Regression would make KNN smarter.
- The Result: Hypothesis Disproved. The 2-feature KNN model suffered a catastrophic failure, missing 13 cancer patients. The 30-feature model (from SVM experiment) only missed 6.
- The Reason: Unlike Logistic Regression (which draws a line), KNN requires spatial context to group neighbors. Stripping 28 features "blinded" the tape measure to the overall biological shape of the cells.

### Experiment B: Hyperparameter Tuning (The Tape Measure Upgrade)
Hypothesis: I can optimize the 30-feature KNN model by tweaking the voting rules and the distance formula using GridSearchCV.
- The Result: The Grid Search selected K=5 and swapped the Euclidean tape measure for the Manhattan Distance (City Block) metric. This dropped the False Negatives from 6 down to 5.
- The Reason: In higher dimensions (30 features), Euclidean math squares the distances, which wildly exaggerates useless background noise. Manhattan distance (absolute sum) is far more stable in higher dimensions, allowing the AI to catch one more sick patient.

### Experiment C: Dimensionality Reduction via PCA
Hypothesis: If 30 features is too noisy, and 2 features is too blind, I can use Principal Component Analysis (PCA) to compress the 30 features into 5 to 20 ultra-dense "Super Features."
- The Result: Hypothesis Disproved. The PCA-compressed KNN model missed 6 to 7 cancer patients, performing worse than the uncompressed model.
- The Reason: PCA is an unsupervised algorithm. It compresses data by looking for mathematical variance, completely blind to the "Malignant" vs. "Benign" answer key. In doing so, it accidentally deleted the subtle, edge-case biological clues necessary to detect the hardest-to-find tumors.

## Final Standings & Lessons Learned
To force the KNN model to hit the required 100% Recall (0 False Negatives), I had to manually hack the probability threshold down to 20% (requiring only 1 out of 5 neighbors to be malignant). While this saved all patients, the "panic rate" jumped to 9 False Positives, nearly double that of Logistic Regression, which is not suitable for deployment in the oncology setting.

### The Ultimate Conclusions:
1. The "No Free Lunch" Theorem is Real: There is no universally "best" algorithm (so far, because I have not deployed other models to see performanc on same sample of dataset). A distance-based algorithm (KNN) fundamentally struggles with overlapping, noisy biological data compared to a probability-based linear algorithm (Logistic Regression) equipped with Cost-Sensitive Learning.
2. Feature Deletion > Feature Compression (For this dataset): Supervised feature selection (L1 Lasso Penalty) vastly outperformed unsupervised feature compression (PCA) because Lasso evaluates features directly against the Target Variable.
3. Understand the Domain: An AI model cannot be evaluated on Accuracy alone. By deeply understanding the medical domain, I successfully engineered a Logistic Regression model that optimized human safety (Recall) over algorithmic perfection.

## Resources
See model [here](https://drive.google.com/file/d/1bmqRh1pbTo_fQTne9U6xMqX85OQLX7V7/view?usp=drive_link)
