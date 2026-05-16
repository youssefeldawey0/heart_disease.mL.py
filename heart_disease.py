import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import make_scorer, accuracy_score, recall_score, roc_auc_score, f1_score
import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np

# ── 1. LOAD & CLEAN ──────────────────────────────────────────
df = pd.read_csv('heart_cleveland_upload.csv')
df['condition'] = (df['condition'] > 0).astype(int)
print("Shape:", df.shape)
print("Target:\n", df['condition'].value_counts())

# ── 2. PREPROCESS ────────────────────────────────────────────
cat_cols = ['cp', 'restecg', 'slope', 'thal']
num_cols = [c for c in df.columns if c not in cat_cols + ['condition']]

X = df.drop('condition', axis=1)
y = df['condition']

X_num = pd.DataFrame(
    SimpleImputer(strategy='median').fit_transform(X[num_cols]),
    columns=num_cols
)
X_cat = pd.DataFrame(
    SimpleImputer(strategy='most_frequent').fit_transform(X[cat_cols]),
    columns=cat_cols
).astype(int)

X_cat_ohe = pd.get_dummies(X_cat, columns=cat_cols)
X_tree = pd.concat([X_num, X_cat_ohe], axis=1)
X_scaled = pd.DataFrame(
    StandardScaler().fit_transform(X_tree),
    columns=X_tree.columns
)

# ── 3. SPLIT ─────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_tree, y, test_size=0.2, random_state=42, stratify=y
)
X_train_sc, X_test_sc, _, _ = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print("Train:", len(X_train), "| Test:", len(X_test))

# ── 4. CV & SCORING ──────────────────────────────────────────
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
scoring = {
    'accuracy': make_scorer(accuracy_score),
    'recall':   make_scorer(recall_score),
    'roc_auc':  make_scorer(roc_auc_score, needs_proba=True),
    'f1':       make_scorer(f1_score)
}

# ── 5. DECISION TREE + GRID SEARCH ───────────────────────────
param_grid = {
    'max_depth':         [3, 5, 7, None],
    'min_samples_split': [2, 10, 20],
    'criterion':         ['gini', 'entropy'],
    'ccp_alpha':         [0.0, 0.01, 0.05]
}
grid_dt = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid, cv=cv, scoring='roc_auc', n_jobs=-1
)
grid_dt.fit(X_train, y_train)
best_dt = grid_dt.best_estimator_
print("\nBest DT params:", grid_dt.best_params_)
cv_dt = cross_validate(best_dt, X_train, y_train, cv=cv, scoring=scoring)

# ── 6. BASELINE MODELS ───────────────────────────────────────
models = {
    'Random Forest (100)': RandomForestClassifier(n_estimators=100, random_state=42),
    'Random Forest (300)': RandomForestClassifier(n_estimators=300, random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'SVM (RBF)':           SVC(kernel='rbf', probability=True, random_state=42)
}
results = {}
results['Decision Tree'] = {m: cv_dt['test_' + m].mean() for m in scoring}
for name, model in models.items():
    X_in = X_train_sc if name in ['Logistic Regression', 'SVM (RBF)'] else X_train
    cv_res = cross_validate(model, X_in, y_train, cv=cv, scoring=scoring)
    results[name] = {m: cv_res['test_' + m].mean() for m in scoring}

# ── 7. PRINT TABLE ───────────────────────────────────────────
print("\n=== Model Comparison (10-Fold CV) ===")
print(f"{'Model':<25} {'Accuracy':>10} {'Recall':>10} {'ROC-AUC':>10} {'F1':>10}")
print("-" * 65)
for name, met in results.items():
    star = " *" if name == 'Decision Tree' else ""
    print(f"{name+star:<25} {met['accuracy']:>10.4f} {met['recall']:>10.4f} "
          f"{met['roc_auc']:>10.4f} {met['f1']:>10.4f}")

# ── 8. PLOT DECISION TREE ────────────────────────────────────
feat_names = list(X_train.columns)
plt.figure(figsize=(20, 10))
plot_tree(best_dt, feature_names=feat_names,
          class_names=['No Disease', 'Disease'],
          filled=True, rounded=True, fontsize=9, max_depth=4)
plt.title("Pruned Decision Tree - Heart Disease Prediction")
plt.tight_layout()
plt.savefig('decision_tree_plot.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: decision_tree_plot.png")

# ── 9. IF-ELSE RULES ─────────────────────────────────────────
rules = export_text(best_dt, feature_names=feat_names, max_depth=5)
print("\n=== Decision Tree Rules ===")
print(rules)
with open('decision_tree_rules.txt', 'w') as f:
    f.write(rules)
print("Saved: decision_tree_rules.txt")

# ── 10. BAR CHART DT vs RF ───────────────────────────────────
m_list = ['accuracy', 'recall', 'roc_auc', 'f1']
dt_vals = [results['Decision Tree'][m]       for m in m_list]
rf_vals = [results['Random Forest (300)'][m] for m in m_list]
x = np.arange(len(m_list))
w = 0.35
fig, ax = plt.subplots(figsize=(8, 5))
b1 = ax.bar(x - w/2, dt_vals, w, label='Decision Tree', color='steelblue')
b2 = ax.bar(x + w/2, rf_vals, w, label='Random Forest 300', color='darkorange')
ax.set_ylabel('Score')
ax.set_title('Decision Tree vs Random Forest')
ax.set_xticks(x)
ax.set_xticklabels(['Accuracy', 'Recall', 'ROC-AUC', 'F1'])
ax.set_ylim(0.5, 1.0)
ax.legend()
ax.bar_label(b1, fmt='%.3f', padding=2, fontsize=8)
ax.bar_label(b2, fmt='%.3f', padding=2, fontsize=8)
plt.tight_layout()
plt.savefig('dt_vs_rf_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: dt_vs_rf_comparison.png")
