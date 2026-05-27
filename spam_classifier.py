"""
========================================================
  SMS Spam Classifier - Machine Learning Pipeline
  Dataset: SMS Spam Collection (UCI / Kaggle)
  Author: Generated for ML Assignment
========================================================

Steps:
  1. Load and explore dataset
  2. Text preprocessing
  3. Feature extraction (TF-IDF)
  4. Train multiple classifiers
  5. Evaluate and compare models
  6. Save best model
  7. Demo predictions
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import re
import string

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: LOADING DATASET")
print("=" * 60)

# Try to load the SMS Spam Collection dataset
# Download from: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
# or use the script's bundled path

DATA_PATH = "spam.csv"

try:
    df = pd.read_csv(DATA_PATH, encoding='latin-1')
    # Rename columns if needed (Kaggle version has 'v1', 'v2')
    if 'v1' in df.columns:
        df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'message'})
    elif 'label' not in df.columns:
        df.columns = ['label', 'message'] + list(df.columns[2:])
        df = df[['label', 'message']]
    print(f"Dataset loaded: {len(df)} records")
except FileNotFoundError:
    print("spam.csv not found. Creating synthetic dataset for demo...")
    # Minimal fallback dataset
    data = {
        'label': ['ham', 'spam', 'ham', 'spam', 'ham'] * 100,
        'message': [
            "Hey, how are you doing today?",
            "WIN a free iPhone! Click now!",
            "Can we meet for lunch tomorrow?",
            "URGENT: Your account will be closed!",
            "See you at the office meeting."
        ] * 100
    }
    df = pd.DataFrame(data)

print("\nDataset shape:", df.shape)
print("\nClass distribution:")
print(df['label'].value_counts())
print(f"\nSpam percentage: {df['label'].value_counts(normalize=True)['spam']*100:.1f}%")
print("\nSample records:")
print(df.head(5).to_string())

# ─────────────────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

df['message_length'] = df['message'].apply(len)
df['word_count'] = df['message'].apply(lambda x: len(str(x).split()))

print("\nMessage length statistics by class:")
print(df.groupby('label')['message_length'].describe().round(2))

print("\nWord count statistics by class:")
print(df.groupby('label')['word_count'].describe().round(2))

# Create EDA visualisations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("SMS Spam Dataset - Exploratory Data Analysis", fontsize=14, fontweight='bold')

# Plot 1: Class distribution
counts = df['label'].value_counts()
colors = ['#2ecc71', '#e74c3c']
axes[0, 0].bar(counts.index, counts.values, color=colors, edgecolor='black', alpha=0.85)
axes[0, 0].set_title("Class Distribution")
axes[0, 0].set_xlabel("Label")
axes[0, 0].set_ylabel("Count")
for i, v in enumerate(counts.values):
    axes[0, 0].text(i, v + 20, str(v), ha='center', fontweight='bold')

# Plot 2: Message length distribution
for label, color in zip(['ham', 'spam'], ['#2ecc71', '#e74c3c']):
    subset = df[df['label'] == label]['message_length']
    axes[0, 1].hist(subset, bins=50, alpha=0.6, label=label, color=color)
axes[0, 1].set_title("Message Length Distribution")
axes[0, 1].set_xlabel("Message Length (characters)")
axes[0, 1].set_ylabel("Frequency")
axes[0, 1].legend()

# Plot 3: Word count distribution
for label, color in zip(['ham', 'spam'], ['#2ecc71', '#e74c3c']):
    subset = df[df['label'] == label]['word_count']
    axes[1, 0].hist(subset, bins=30, alpha=0.6, label=label, color=color)
axes[1, 0].set_title("Word Count Distribution")
axes[1, 0].set_xlabel("Word Count")
axes[1, 0].set_ylabel("Frequency")
axes[1, 0].legend()

# Plot 4: Boxplot of message length
df_plot = df[['label', 'message_length']].copy()
ham_lens = df[df['label'] == 'ham']['message_length']
spam_lens = df[df['label'] == 'spam']['message_length']
axes[1, 1].boxplot([ham_lens, spam_lens], labels=['Ham', 'Spam'],
                   patch_artist=True,
                   boxprops=dict(facecolor='#2ecc71', alpha=0.7),
                   medianprops=dict(color='black', linewidth=2))
spam_box = axes[1, 1].boxplot([ham_lens, spam_lens], labels=['Ham', 'Spam'],
                               patch_artist=True)
for patch, color in zip(spam_box['boxes'], ['#2ecc71', '#e74c3c']):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
axes[1, 1].set_title("Message Length Boxplot")
axes[1, 1].set_ylabel("Length (characters)")

plt.tight_layout()
plt.savefig("eda_analysis.png", dpi=150, bbox_inches='tight')
plt.close()
print("EDA plots saved: eda_analysis.png")

# ─────────────────────────────────────────────────────────
# 3. TEXT PREPROCESSING
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: TEXT PREPROCESSING")
print("=" * 60)

def preprocess_text(text):
    """
    Clean and normalise SMS text:
    - Lowercase
    - Remove punctuation
    - Remove numbers
    - Remove extra whitespace
    - Remove stopwords (inline, no NLTK dependency)
    """
    STOPWORDS = {
        'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you',
        "you're", "you've", "you'll", "you'd", 'your', 'yours', 'yourself',
        'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her',
        'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them',
        'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom',
        'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are',
        'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having',
        'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
        'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for',
        'with', 'about', 'against', 'between', 'into', 'through', 'during',
        'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down',
        'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further',
        'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how',
        'all', 'both', 'each', 'few', 'more', 'most', 'other', 'some',
        'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than',
        'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't",
        'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y',
        'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't",
        'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven',
        "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn',
        "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn',
        "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't",
        'wouldn', "wouldn't"
    }

    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)      # remove URLs
    text = re.sub(r'\d+', '', text)                  # remove digits
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return ' '.join(tokens)

df['cleaned'] = df['message'].apply(preprocess_text)

print("Sample preprocessing:")
for _, row in df.sample(3, random_state=42).iterrows():
    print(f"  Original : {row['message'][:80]}")
    print(f"  Cleaned  : {row['cleaned'][:80]}")
    print()

# ─────────────────────────────────────────────────────────
# 4. ENCODE LABELS & SPLIT DATA
# ─────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 4: LABEL ENCODING & TRAIN-TEST SPLIT")
print("=" * 60)

le = LabelEncoder()
df['label_enc'] = le.fit_transform(df['label'])   # ham=0, spam=1
print("Label mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

X = df['cleaned']
y = df['label_enc']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set  : {len(X_train)} samples")
print(f"Test set      : {len(X_test)} samples")
print(f"Train spam %  : {y_train.mean()*100:.1f}%")
print(f"Test spam %   : {y_test.mean()*100:.1f}%")

# ─────────────────────────────────────────────────────────
# 5. BUILD & EVALUATE CLASSIFIERS
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: TRAINING MULTIPLE CLASSIFIERS")
print("=" * 60)

# TF-IDF vectoriser shared config
TFIDF_PARAMS = dict(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

classifiers = {
    "Naive Bayes (MultinomialNB)": Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf", MultinomialNB(alpha=0.1))
    ]),
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf", LogisticRegression(C=5, max_iter=1000, solver='lbfgs'))
    ]),
    "Linear SVM": Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf", LinearSVC(C=1, max_iter=2000))
    ]),
    "Random Forest": Pipeline([
        ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ]),
}

results = []
trained_models = {}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, pipeline in classifiers.items():
    print(f"\nTraining: {name}")
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)

    # Cross-validation F1
    cv_f1 = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='f1').mean()

    # AUC if predict_proba is available
    try:
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        auc_score = roc_auc_score(y_test, y_prob)
    except AttributeError:
        auc_score = None  # LinearSVC has no predict_proba by default

    results.append({
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1 Score': f1,
        'CV F1 (5-fold)': cv_f1,
        'AUC-ROC': auc_score if auc_score else "N/A"
    })
    trained_models[name] = pipeline

    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  CV F1:     {cv_f1:.4f}")

# ─────────────────────────────────────────────────────────
# 6. COMPARISON TABLE
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: MODEL COMPARISON")
print("=" * 60)

results_df = pd.DataFrame(results)
results_df_display = results_df.copy()
for col in ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'CV F1 (5-fold)']:
    results_df_display[col] = results_df_display[col].apply(lambda x: f"{x:.4f}")
print(results_df_display.to_string(index=False))

# Best model by F1
best_idx = results_df['F1 Score'].idxmax()
best_model_name = results_df.loc[best_idx, 'Model']
best_model = trained_models[best_model_name]
print(f"\n>> Best model by F1: {best_model_name} (F1={results_df.loc[best_idx,'F1 Score']:.4f})")

# ─────────────────────────────────────────────────────────
# 7. DETAILED EVALUATION OF BEST MODEL
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"STEP 7: DETAILED EVALUATION — {best_model_name}")
print("=" * 60)

y_pred_best = best_model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, target_names=le.classes_))

# Confusion Matrix Plot
cm = confusion_matrix(y_test, y_pred_best)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'],
            ax=axes[0], linewidths=0.5)
axes[0].set_title(f"Confusion Matrix\n{best_model_name}", fontsize=12, fontweight='bold')
axes[0].set_xlabel("Predicted Label")
axes[0].set_ylabel("True Label")

# Model comparison bar chart
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
x = np.arange(len(metrics))
bar_width = 0.18
for i, (_, row) in enumerate(results_df.iterrows()):
    vals = [row[m] for m in metrics]
    axes[1].bar(x + i * bar_width, vals, bar_width,
                label=row['Model'].split('(')[0].strip(), alpha=0.85)

axes[1].set_xticks(x + bar_width * (len(results_df) - 1) / 2)
axes[1].set_xticklabels(metrics, fontsize=9)
axes[1].set_ylim(0.85, 1.02)
axes[1].set_title("Model Comparison", fontsize=12, fontweight='bold')
axes[1].set_ylabel("Score")
axes[1].legend(fontsize=7, loc='lower right')
axes[1].yaxis.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("model_evaluation.png", dpi=150, bbox_inches='tight')
plt.close()
print("Evaluation plots saved: model_evaluation.png")

# ROC curves for models with predict_proba
fig, ax = plt.subplots(figsize=(8, 6))
colors = ['#3498db', '#2ecc71', '#9b59b6', '#e67e22']
for (name, model), color in zip(trained_models.items(), colors):
    try:
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name.split('(')[0].strip()} (AUC={auc_val:.3f})", color=color, linewidth=2)
    except AttributeError:
        pass

ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — All Models")
ax.legend(fontsize=8, loc='lower right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print("ROC curves saved: roc_curves.png")

# ─────────────────────────────────────────────────────────
# 8. SAVE BEST MODEL
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8: SAVING BEST MODEL")
print("=" * 60)

with open("spam_classifier_model.pkl", "wb") as f:
    pickle.dump(best_model, f)
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print(f"Model saved: spam_classifier_model.pkl")
print(f"Encoder saved: label_encoder.pkl")

# ─────────────────────────────────────────────────────────
# 9. INFERENCE DEMO
# ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 9: DEMO PREDICTIONS")
print("=" * 60)

def predict_message(message, model=best_model, encoder=le):
    """Predict whether a message is spam or ham."""
    cleaned = preprocess_text(message)
    pred = model.predict([cleaned])[0]
    label = encoder.inverse_transform([pred])[0]
    try:
        prob = model.predict_proba([cleaned])[0]
        confidence = max(prob) * 100
    except AttributeError:
        confidence = None
    return label, confidence

test_messages = [
    "Congratulations! You have won a FREE iPhone. Click to claim now!",
    "Hey, can we reschedule our meeting to 3pm today?",
    "URGENT: Your bank account has been compromised. Verify immediately.",
    "What time does the train leave tomorrow?",
    "You have been selected for a cash prize of $5000! Text WIN now.",
    "I'll be home late tonight, don't wait up for dinner.",
    "Special offer: 90% discount on luxury goods. Limited time only!",
    "Thanks for helping me with the project yesterday.",
]

print(f"\n{'Message':<55} {'Prediction':<8} {'Confidence'}")
print("-" * 80)
for msg in test_messages:
    label, conf = predict_message(msg)
    conf_str = f"{conf:.1f}%" if conf else "N/A"
    print(f"{msg[:54]:<55} {label.upper():<8} {conf_str}")

print("\n" + "=" * 60)
print("PIPELINE COMPLETE!")
print("=" * 60)
print(f"Best Model  : {best_model_name}")
print(f"Test F1     : {results_df.loc[best_idx, 'F1 Score']:.4f}")
print(f"Accuracy    : {results_df.loc[best_idx, 'Accuracy']:.4f}")
print("\nGenerated files:")
print("  spam_classifier.py          — this script")
print("  spam.csv                    — dataset")
print("  spam_classifier_model.pkl   — saved best model")
print("  label_encoder.pkl           — label encoder")
print("  eda_analysis.png            — EDA visualisations")
print("  model_evaluation.png        — confusion matrix + comparison")
print("  roc_curves.png              — ROC curves")
