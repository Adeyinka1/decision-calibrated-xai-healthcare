# Decision-Calibrated Explainable AI (DC-XAI) for Reliability-Aware Clinical Predictions

This repository contains the implementation of **Decision-Calibrated Explainable AI (DC-XAI)**, a reliability-aware framework for evaluating when machine learning predictions in healthcare should be trusted, treated with caution, or deferred for human review.

The project is based on the manuscript:

**Decision-Calibrated Explainable AI for Reliability-Aware Clinical Predictions: A Stability-Based Framework**  
JMIR Preprints, 2026  
Preprint: https://preprints.jmir.org/preprint/100751

---

## Project Overview

Machine learning models in healthcare can achieve strong predictive performance while still producing unreliable or unstable predictions at the individual patient level. Conventional metrics such as accuracy, AUROC, and F1-score evaluate aggregate performance, but they do not tell a clinician whether a specific prediction is reliable.

This project introduces a **Decision-Calibrated Explainable AI (DC-XAI)** framework that evaluates prediction reliability using two complementary stability signals:

1. **Prediction Stability**  
   Measures how much a model’s predicted probability changes under small perturbations to patient features.

2. **Explanation Stability**  
   Measures whether the most important explanatory features remain consistent under perturbation using SHAP-based Top-K feature overlap.

These signals are combined into a three-tier triage system:

| Decision | Meaning |
|---|---|
| `ACCEPT` | Prediction and explanation are stable |
| `ACCEPT_WITH_CAUTION` | Prediction is stable but explanation is unstable |
| `DEFER` | Prediction is unstable and should be escalated for human review |

---

## Core Research Contribution

This project moves beyond standard explainable AI by asking:

> Can we trust the explanation and the prediction, not just generate an explanation?

The main contributions are:

- A dual-signal reliability framework combining prediction stability and explanation stability
- A triage-based decision system for clinical AI outputs
- The **Stability–Accuracy Gap**, a metric comparing accuracy between accepted and deferred predictions
- Identification of **Brittle Stability** in tree-based models such as XGBoost
- Identification of **Redundant Path Instability** in neural networks
- A practical workflow for architecture-aware trust calibration in clinical AI

---

## Dataset

This project was developed using the **MIMIC-IV critical care dataset** for in-hospital mortality prediction.

Due to the MIMIC-IV data use agreement, the dataset is **not included in this repository**.

Researchers who wish to reproduce the work must obtain credentialed access through PhysioNet:

https://physionet.org/content/mimiciv/

Users must complete the required training and data use agreement before accessing MIMIC-IV.

---

## Repository Structure

```text
decision-calibrated-xai/
│
├── README.md
├── .gitignore
├── requirements.txt
│
├── src/
│   ├── data_loader.py
│   ├── train_logistic.py
│   ├── train_xgboost.py
│   ├── train_mlp.py
│   ├── explainability_core.py
|   ├── reliability_core.py    
│   ├── model_evaluation.py
│   ├── model_comparison.py
│   └── model_discovery_visuals.py
│
│
├── outputs/
│   ├── figures/
│   └── tables/
│
│
└── data/
    ├── raw/
    └── processed/
    
```
Note: data/, trained model files, and large output files are excluded from version control.

## Methodology
### 1. Model Training

The framework was evaluated across three model classes:

- Logistic Regression
- XGBoost
- Multi-Layer Perceptron

These models were selected to compare reliability behaviour across linear, tree-based, and neural architectures.

### 2. Two-Level Evaluation Strategy

The project uses a two-level evaluation design:

Level 1: Full Test Set Evaluation

Standard model performance metrics are computed on the full test set:

- Accuracy
- Precision
- Recall
- F1-score
- AUROC

Level 2: Stability Analysis

Reliability metrics are computed on a representative stratified subset.

For each patient record, small perturbations are applied to numerical features, and the model is evaluated repeatedly.

### Stability Metrics
### Prediction Stability

Prediction stability is defined as the variance of model outputs under perturbation:

$$
S_p(x)=\frac{1}{N}\sum_{i=1}^{N}\left(f(x+\epsilon_i)-\bar{y}\right)^2
$$

where:

- N is the number of perturbations
- f(x) is the model prediction
- εᵢ is stochastic Gaussian perturbation
- ȳ is the mean prediction across perturbations

### Explanation Stability

Explanation stability is computed using Top-K SHAP feature overlap:

$$
S_e(x)=\frac{1}{N}\sum_{i=1}^{N}
\frac{
\left|\text{TopK}(x)\cup\text{TopK}(x+\epsilon_i)\right|
}{
\left|\text{TopK}(x)\cap\text{TopK}(x+\epsilon_i)\right|
}
$$

where TopK(x) represents the top-ranked features by SHAP attribution magnitude.

### DC-XAI Decision Logic
| Prediction Stability | Explanation Stability | Decision              |
| -------------------- | --------------------- | --------------------- |
| Stable               | Stable                | `ACCEPT`              |
| Stable               | Unstable              | `ACCEPT_WITH_CAUTION` |
| Unstable             | Any                   | `DEFER`               |

The decision hierarchy prioritises prediction stability because an unstable prediction signals fundamental unreliability, whereas explanation instability may still occur in correct predictions due to redundant feature pathways.

## Key Findings

The study found that stability-based reliability is architecture-dependent.

## Logistic Regression

Logistic Regression showed a strong relationship between instability and prediction error. This suggests that stability is a reliable proxy for correctness in linear models.

## XGBoost

XGBoost demonstrated Brittle Stability, where predictions remained stable even when incorrect. This indicates that low prediction variance is not always a reliable safety signal for tree-based models.

## MLP

The MLP demonstrated Redundant Path Instability, where explanations varied despite predictions remaining correct. This suggests that explanation instability in neural networks may reflect representational flexibility rather than prediction failure.

## Main Outputs

The project generates:

- Full test set model performance tables
- Reliability results by decision group
- Stability–Accuracy Gap tables
- Prediction variance distributions
- Explanation stability distributions
- Stability–accuracy curves
- DC-XAI conceptual diagrams

## Installation

Clone the repository:

    git clone https://github.com/Adeyinka1/decision-calibrated-xai-healthcare.git
    cd decision-calibrated-xai-healthcare

Create a virtual environment:
    
    python -m venv .venv

Activate the environment:

Windows:

    .venv\Scripts\activate
Mac/Linux:
    
    pip install -r requirements.txt
Install dependencies:
    
    pip install -r requirements.txt

## Example Workflow

Train models:
    
    python src/train_logistic.py
    python src/train_xgboost.py
    python src/train_mlp.py

Run reliability analysis:
    
    python src/explainability_core.py

Generate comparison tables:

    python src/model_comparison.py

Generate figures:

    python src/model_discovery_visuals.py

## Important Data Notice

This repository does not contain:

- MIMIC-IV data
- patient-level records
- protected health information
- credentialed-access data files

Users are responsible for obtaining and managing access to MIMIC-IV in accordance with PhysioNet requirements.

## Ethical and Responsible AI Statement

This project is intended for research purposes only. It does not provide clinical advice and should not be used for real-world medical decision-making without appropriate clinical validation, regulatory review, and human oversight.

The framework is designed to support safer AI deployment by identifying unstable predictions and encouraging human-in-the-loop review.

## Citation

If you use this repository or build upon this work, please cite:
    
    AA and FA. Decision-Calibrated Explainable AI for Reliability-Aware Clinical Predictions: A Stability-Based Framework. JMIR Preprints. 2026. Available at: https://preprints.jmir.org/preprint/100751

## Author Contributions

AA conceived the study, designed the DC-XAI framework, implemented the experiments, conducted analysis, interpreted results, and prepared the manuscript.

FA contributed to conceptual refinement, manuscript review, interpretation of findings, and revision of the final manuscript.

## License

This repository is released for research and educational use.

Recommended license: MIT License.

## Contact

For questions about this project, please contact the corresponding author through the JMIR Preprints page or GitHub issues.