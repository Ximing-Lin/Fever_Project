# Machine Learning Framework for Fever Etiology Diagnosis

This repository contains the source code and reproduction framework for the study: **"Differential Diagnosis of Fever Etiologies (Bacterial, Rickettsial, Non-infectious) using Machine Learning"**.

##  Data Privacy Statement
Due to patient privacy regulations and the pending publication of this research, the original clinical dataset is not publicly available at this stage. To ensure reproducibility, we provide a Synthetic Data Generator (create_demo_data.py) that creates a dummy dataset for verifying code logic. The complete anonymized dataset will be made available upon the official publication of this article.

##  Repository Structure

The project is organized as follows:

```text
Fever_Project/
├── src/                        # Source Code
│   ├── create_demo_data.py     # [Step 1] Generates synthetic data with random missing values
│   ├── data_prepare.py         # [Step 2] Handles imputation, outlier removal, and data splitting
│   └── train.py                # [Step 3] Main script for feature engineering and model training
│
├── data/                       # Data Directory
│   ├── raw/                    # Stores the generated 'metadata.xlsx'
│   └── processed/              # Stores the cleaned train/test split files
│
├── results/                    # Output Directory
│   ├── models_results/         # Saved trained models and performance logs
│   └── hyperparameter_tuning/  # Logs from Grid/Random search
│
├── environment.yml             # Python dependencies configuration
└── README.md                   # Project documentation

Please execute the scripts in the following order to reproduce the analysis:

1. Setup Environment

Bash

conda env create -f environment.yml
conda activate fever_ml_env
2. Generate Synthetic Data Creates a dummy dataset (data/raw/metadata.xlsx) to simulate the clinical environment.

Bash

python src/create_demo_data.py
3. Data Preprocessing Performs intelligent imputation and generates stratified train/test splits (full_train_data.xlsx).

Bash

python src/data_prepare.py
4. Train Models Runs the full pipeline: Feature Engineering (Polynomial+SVD) -> Model Training (XGBoost/Stacking) -> Evaluation.

Bash

python src/train.py
All performance metrics, ROC curves, and threshold recommendations will be saved in the results/ folder.