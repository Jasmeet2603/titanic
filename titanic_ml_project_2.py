# ============================================================
#  TITANIC SURVIVAL PREDICTION - ML Laboratory Project
#  Subject: LPCIT-114 | Guru Nanak Dev Engineering College
# ============================================================

import matplotlib
matplotlib.use('Agg')  # Saves graphs as files WITHOUT opening popup windows

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, roc_auc_score, roc_curve
)

import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("   TITANIC SURVIVAL PREDICTION - ML Project")
print("   Subject: LPCIT-114 | GNDEC Ludhiana")
print("=" * 60)

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================
df = pd.read_csv('train.csv')
print(f"\n[STEP 1] Dataset Loaded: {df.shape[0]} passengers, {df.shape[1]} features")
print(df.head())
print("\nMissing Values:\n", df.isnull().sum())

# ============================================================
# STEP 2: DATA PRE-PROCESSING
# ============================================================

# Drop unnecessary columns
df.drop(['Name', 'Ticket', 'Cabin', 'PassengerId'], axis=1, inplace=True)

# Fill missing values properly
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Encode categorical variables
df['Sex'] = df['Sex'].map({'female': 0, 'male': 1})
df['Embarked'] = df['Embarked'].map({'C': 0, 'Q': 1, 'S': 2})

# 🔥 FORCE remove any remaining NaN (final safety)
df = df.dropna().reset_index(drop=True)

# 🔥 Ensure all data is numeric
df = df.astype(float)

print("Final NaN check:\n", df.isnull().sum())

# ============================================================
# STEP 3: EXPLORATORY DATA ANALYSIS
# ============================================================
print("\n[STEP 3] Generating EDA Graphs...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.subplots_adjust(hspace=0.55, wspace=0.35)
fig.suptitle('EXPLORATORY DATA ANALYSIS — Titanic Dataset', fontsize=15, fontweight='bold')

# Graph 1
sns.countplot(x='Survived', data=df, ax=axes[0,0], palette='Set2')
axes[0,0].set_title('Graph 1: Survival Count\n(0 = Died, 1 = Survived)', fontsize=11, fontweight='bold', pad=10)
axes[0,0].set_xlabel('0 = Did Not Survive  |  1 = Survived', fontsize=9)
axes[0,0].set_ylabel('Number of Passengers', fontsize=9)
axes[0,0].text(0.5, -0.22, 'Observation: 549 passengers died, only 342 survived',
               transform=axes[0,0].transAxes, ha='center', fontsize=9, color='darkred', style='italic')
for p in axes[0,0].patches:
    axes[0,0].annotate(f'{int(p.get_height())}',
        (p.get_x() + p.get_width()/2., p.get_height()),
        ha='center', va='bottom', fontsize=12, fontweight='bold')

# Graph 2
sns.countplot(x='Sex', hue='Survived', data=df, ax=axes[0,1], palette='Set1')
axes[0,1].set_title('Graph 2: Survival by Gender\n(0 = Female, 1 = Male)', fontsize=11, fontweight='bold', pad=10)
axes[0,1].set_xlabel('0 = Female  |  1 = Male', fontsize=9)
axes[0,1].set_ylabel('Number of Passengers', fontsize=9)
axes[0,1].legend(title='0=Died  1=Survived', fontsize=8)
axes[0,1].text(0.5, -0.22, 'Observation: Females survived MORE (Women & children first!)',
               transform=axes[0,1].transAxes, ha='center', fontsize=9, color='darkred', style='italic')
for p in axes[0,1].patches:
    axes[0,1].annotate(f'{int(p.get_height())}',
        (p.get_x() + p.get_width()/2., p.get_height()),
        ha='center', va='bottom', fontsize=10, fontweight='bold')

# Graph 3
axes[1,0].hist(df['Age'], bins=30, color='steelblue', edgecolor='black')
axes[1,0].set_title('Graph 3: Age Distribution\nof All Passengers', fontsize=11, fontweight='bold', pad=10)
axes[1,0].set_xlabel('Age (years)', fontsize=9)
axes[1,0].set_ylabel('Number of Passengers', fontsize=9)
axes[1,0].axvline(df['Age'].median(), color='red', linestyle='--', linewidth=2,
                  label=f'Median = {df["Age"].median():.0f} yrs (used to fill missing)')
axes[1,0].legend(fontsize=8)
axes[1,0].text(0.5, -0.22, 'Observation: Most passengers were aged 20-35 years',
               transform=axes[1,0].transAxes, ha='center', fontsize=9, color='darkred', style='italic')

# Graph 4
sns.countplot(x='Pclass', hue='Survived', data=df, ax=axes[1,1], palette='Set3')
axes[1,1].set_title('Graph 4: Survival by Passenger Class\n(1=First, 2=Second, 3=Third)', fontsize=11, fontweight='bold', pad=10)
axes[1,1].set_xlabel('1=First Class (Rich)  |  2=Second  |  3=Third (Poor)', fontsize=9)
axes[1,1].set_ylabel('Number of Passengers', fontsize=9)
axes[1,1].legend(title='0=Died  1=Survived', fontsize=8)
axes[1,1].text(0.5, -0.22, 'Observation: 1st class survived most — closest to lifeboats',
               transform=axes[1,1].transAxes, ha='center', fontsize=9, color='darkred', style='italic')
for p in axes[1,1].patches:
    axes[1,1].annotate(f'{int(p.get_height())}',
        (p.get_x() + p.get_width()/2., p.get_height()),
        ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.savefig('eda_plots.png', dpi=150, bbox_inches='tight')
plt.close('all')
print("  eda_plots.png saved! ✓")

# ============================================================
# STEP 4: TRAIN/TEST SPLIT
# ============================================================
print("\n[STEP 4] Train-Test Split...")
X = df.drop('Survived', axis=1)
y = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"  Training: {X_train.shape[0]} passengers | Testing: {X_test.shape[0]} passengers")

# ============================================================
# STEP 5: TRAIN ALL 5 MODELS
# ============================================================
print("\n[STEP 5] Training 5 ML Models...")

models = {
    'Logistic Regression': LogisticRegression(max_iter=200),
    'Decision Tree':       DecisionTreeClassifier(random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'KNN (k=5)':           KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes':         GaussianNB()
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    results[name] = {'model': model, 'accuracy': acc, 'auc': auc, 'y_pred': y_pred}
    print(f"  {name}: Accuracy={acc*100:.2f}%  AUC={auc:.4f}  ✓")

# ============================================================
# STEP 6: CONFUSION MATRIX
# ============================================================
print("\n[STEP 6] Generating Confusion Matrix...")
best_name = max(results, key=lambda x: results[x]['accuracy'])
best = results[best_name]

plt.figure(figsize=(7, 5))
cm = confusion_matrix(y_test, best['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Predicted:\nNOT Survived", "Predicted:\nSURVIVED"],
            yticklabels=["Actual:\nNOT Survived", "Actual:\nSURVIVED"],
            annot_kws={'size': 16, 'weight': 'bold'})
plt.title(
    f'Confusion Matrix — Best Model: {best_name} ({best["accuracy"]*100:.2f}% Accuracy)\n'
    f'Diagonal = Correct Predictions ✓  |  Off-diagonal = Wrong Predictions ✗',
    fontsize=11, fontweight='bold', pad=15
)
plt.ylabel('ACTUAL (Real Answer)', fontsize=11, fontweight='bold')
plt.xlabel("MODEL'S PREDICTION", fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close('all')
print(f"  Best Model = {best_name} | confusion_matrix.png saved! ✓")

# ============================================================
# STEP 7: CLASSIFICATION REPORT
# ============================================================
print(f"\n[STEP 7] Classification Report — {best_name}:")
print(classification_report(y_test, best['y_pred'],
                             target_names=['Not Survived', 'Survived']))

# ============================================================
# STEP 8: ROC CURVE
# ============================================================
print("\n[STEP 8] Generating ROC Curve...")
plt.figure(figsize=(9, 6))
colors = ['blue', 'green', 'red', 'purple', 'orange']
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['model'].predict_proba(X_test)[:, 1])
    plt.plot(fpr, tpr, color=color, linewidth=2.5,
             label=f'{name}  (AUC = {res["auc"]:.3f})')

plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Guess (AUC=0.50)')
plt.xlabel('False Positive Rate\n(Predicted Survived but Actually Died)', fontsize=10)
plt.ylabel('True Positive Rate\n(Correctly Identified Survivors)', fontsize=10)
plt.title(
    'ROC Curve — Comparing All 5 ML Models\n'
    'Curve closer to TOP-LEFT = Better  |  AUC: 1.0=Perfect, 0.5=Random Guess',
    fontsize=11, fontweight='bold'
)
plt.legend(loc='lower right', fontsize=9, title='Models & AUC Scores')
plt.annotate('BEST REGION\n(Top-Left)', xy=(0.08, 0.90), fontsize=9,
             color='darkgreen', fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=150, bbox_inches='tight')
plt.close('all')
print("  roc_curve.png saved! ✓")

# ============================================================
# STEP 9: MODEL COMPARISON
# ============================================================
print("\n[STEP 9] Generating Model Comparison Chart...")
model_names = list(results.keys())
accuracies = [results[m]['accuracy'] * 100 for m in model_names]
auc_scores = [results[m]['auc'] * 100 for m in model_names]

x = np.arange(len(model_names))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 7))
bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy (%)', color='steelblue', edgecolor='black')
bars2 = ax.bar(x + width/2, auc_scores,  width, label='AUC-ROC (%)', color='coral', edgecolor='black')
ax.set_xlabel('Machine Learning Models', fontsize=11)
ax.set_ylabel('Score (%)', fontsize=11)
ax.set_title(
    'Final Comparison — All 5 ML Models\n'
    'Blue = Accuracy  |  Red = AUC-ROC Score  |  Higher = Better',
    fontsize=12, fontweight='bold'
)
ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=10, ha='right', fontsize=10)
ax.legend(fontsize=10)
ax.set_ylim(0, 120)
ax.bar_label(bars1, fmt='%.1f%%', padding=3, fontsize=9, fontweight='bold')
ax.bar_label(bars2, fmt='%.1f%%', padding=3, fontsize=9, fontweight='bold')

best_idx = model_names.index(best_name)
ax.annotate(f'WINNER\n{best_name}',
            xy=(best_idx - width/2, accuracies[best_idx]),
            xytext=(best_idx, accuracies[best_idx] + 13),
            ha='center', fontsize=10, color='darkgreen', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='darkgreen', lw=2))

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.close('all')
print("  model_comparison.png saved! ✓")

# ============================================================
# STEP 10: FEATURE IMPORTANCE
# ============================================================
print("\n[STEP 10] Generating Feature Importance...")
rf_model = results['Random Forest']['model']
feat_imp = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(9, 6))
feat_imp.plot(kind='bar', color='teal', edgecolor='black')
plt.title(
    'Feature Importance — What factors influenced survival the most?\n'
    'Taller bar = More important for prediction (from Random Forest)',
    fontsize=11, fontweight='bold'
)
plt.xlabel('Features  [Sex=Gender | Pclass=Ticket Class | Fare=Price | Age | SibSp=Siblings | Parch=Parents]', fontsize=9)
plt.ylabel('Importance Score (0 to 1)', fontsize=10)
plt.xticks(rotation=30, ha='right', fontsize=10)
for i, val in enumerate(feat_imp.values):
    plt.text(i, val + 0.004, f'{val:.3f}', ha='center', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.close('all')
print("  feature_importance.png saved! ✓")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("   FINAL RESULTS SUMMARY")
print("=" * 60)
print(f"\n  {'Model':<22} {'Accuracy':>10} {'AUC-ROC':>10}")
print("  " + "-" * 48)
for name in model_names:
    flag = "  <- BEST" if name == best_name else ""
    print(f"  {name:<22} {results[name]['accuracy']*100:>9.2f}% {results[name]['auc']:>10.4f}{flag}")

print(f"\n  Winner   : {best_name}")
print(f"  Accuracy : {best['accuracy']*100:.2f}%")
print(f"  AUC-ROC  : {best['auc']:.4f}")
print("\n  All output files saved in your titanic folder:")
print("    eda_plots.png")
print("    confusion_matrix.png")
print("    roc_curve.png")
print("    model_comparison.png")
print("    feature_importance.png")
print("\n" + "=" * 60)
print("   PROJECT COMPLETE! Best of luck 🎓")
print("=" * 60)
