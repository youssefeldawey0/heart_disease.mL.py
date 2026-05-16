# ❤️ Heart Disease Prediction using Machine Learning

A machine learning project for predicting heart disease using multiple classification algorithms and comparing their performance using cross-validation metrics.

The project includes:

* Data preprocessing
* Feature scaling
* Missing value handling
* Model training
* Hyperparameter tuning
* Cross-validation
* Decision tree visualization
* Performance comparison charts

Built using **Python**, **Scikit-learn**, **Pandas**, and **Matplotlib**. 

---

# 📌 Project Overview

The goal of this project is to predict whether a patient has heart disease using medical attributes from the Cleveland Heart Disease dataset.

The system trains multiple machine learning models and compares them using:

* Accuracy
* Recall
* ROC-AUC
* F1-Score

The project also visualizes:

* A pruned Decision Tree
* Decision rules
* Model comparison charts

---

# 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn

---

# 📂 Dataset

Dataset used:

```plaintext id="6pk11p"
heart_cleveland_upload.csv
```

The dataset contains patient medical information such as:

* Chest pain type
* Resting ECG
* Cholesterol
* Blood pressure
* Maximum heart rate
* Thalassemia
* Exercise-induced angina
* And other clinical features

The target variable:

```python id="ocq77r"
condition
```

* `0` → No heart disease
* `1` → Heart disease detected

---

# ⚙️ Project Workflow

## 1️⃣ Data Loading & Cleaning

The dataset is loaded using Pandas and cleaned before training. 

### Operations Performed

* Read CSV file
* Convert target to binary classification
* Inspect dataset shape
* Check class distribution

---

## 2️⃣ Data Preprocessing

### Missing Value Handling

The project uses:

* Median imputation for numerical columns
* Most frequent imputation for categorical columns

### Encoding

Categorical features are converted using:

* One-Hot Encoding

### Feature Scaling

Numerical data is standardized using:

* StandardScaler



---

# 🔀 Train-Test Split

The dataset is split into:

* 80% Training Data
* 20% Testing Data

Using:

```python id="y7dc0j"
train_test_split()
```

with stratification for balanced classes. 

---

# 📊 Cross Validation & Evaluation

The project uses:

* 10-Fold Stratified Cross Validation

Evaluation metrics:

* Accuracy
* Recall
* ROC-AUC
* F1 Score



---

# 🌳 Models Used

## 🔹 Decision Tree

Uses GridSearchCV for hyperparameter tuning.

### Tuned Parameters

* max_depth
* min_samples_split
* criterion
* ccp_alpha



---

## 🔹 Random Forest

Two Random Forest models are tested:

* 100 estimators
* 300 estimators

---

## 🔹 Gradient Boosting

Boosting-based ensemble classifier for stronger prediction performance.

---

## 🔹 Logistic Regression

Linear classification model trained on scaled data.

---

## 🔹 Support Vector Machine (RBF Kernel)

Non-linear classification using:

* RBF kernel
* Probability estimation enabled



---

# 📈 Model Comparison

The project compares all models using cross-validation metrics and prints a formatted comparison table.

Metrics compared:

* Accuracy
* Recall
* ROC-AUC
* F1 Score



---

# 🌲 Decision Tree Visualization

The best pruned Decision Tree is visualized using:

```python id="cdy2i4"
plot_tree()
```

Features:

* Colored nodes
* Rounded edges
* Feature names
* Disease / No Disease labels

Saved as:

```plaintext id="w0g20l"
decision_tree_plot.png
```



---

# 📜 Decision Rules Export

The project exports Decision Tree rules in human-readable IF-ELSE format using:

```python id="8c5u1c"
export_text()
```

Saved as:

```plaintext id="7s9v4x"
decision_tree_rules.txt
```



---

# 📊 Performance Visualization

A bar chart compares:

* Decision Tree
* Random Forest (300 estimators)

Metrics displayed:

* Accuracy
* Recall
* ROC-AUC
* F1 Score

Saved as:

```plaintext id="uxr8s3"
dt_vs_rf_comparison.png
```



---

# 🚀 How to Run

## 1️⃣ Install Required Libraries

```bash id="s25otw"
pip install pandas numpy matplotlib scikit-learn
```

---

## 2️⃣ Place Dataset File

Make sure:

```plaintext id="0m7ek6"
heart_cleveland_upload.csv
```

is in the same project folder.

---

## 3️⃣ Run the Program

```bash id="rkwd8s"
python main.py
```

---

# 📁 Output Files

The project generates:

| File                    | Description                 |
| ----------------------- | --------------------------- |
| decision_tree_plot.png  | Visualized Decision Tree    |
| decision_tree_rules.txt | Decision Tree IF-ELSE rules |
| dt_vs_rf_comparison.png | Model comparison chart      |

---

# 🎯 Learning Objectives

This project demonstrates:

* Data preprocessing
* Classification algorithms
* Hyperparameter tuning
* Cross-validation
* Feature engineering
* Model evaluation
* Decision tree visualization
* Machine learning workflows

---

# 📌 Machine Learning Concepts Used

* Classification
* Ensemble Learning
* Decision Trees
* Random Forest
* Gradient Boosting
* Support Vector Machines
* Logistic Regression
* Cross Validation
* Feature Scaling
* One-Hot Encoding

---

# 👩‍💻 Developed By

* Rawan Ibrahem
* Youssef Ahmed

---

# 📄 License

This project was developed for educational and academic purposes.
