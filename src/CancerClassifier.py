import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# -------------------------
# Load dataset
# -------------------------
df = pd.read_csv("src/BreastCancerWisc.csv")

# Drop useless columns
df = df.drop(columns=["id", "Unnamed: 32"], errors='ignore')

# Convert diagnosis M/B into 1/0
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

# Split features and labels
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

# -------------------------
# Train/test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardization for LR & SVM
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------
# Logistic Regression
# -------------------------
log_reg = LogisticRegression(max_iter=500)
log_reg.fit(X_train_scaled, y_train)

log_pred = log_reg.predict(X_test_scaled)
log_acc = accuracy_score(y_test, log_pred)

# -------------------------
# GDA 
# -------------------------
gda = GaussianNB()
gda.fit(X_train, y_train) 

gda_pred = gda.predict(X_test)
gda_acc = accuracy_score(y_test, gda_pred)

# -------------------------
# SVM (RBF kernel)
# -------------------------
svm = SVC(kernel="rbf", C=2, gamma="scale")
svm.fit(X_train_scaled, y_train)

svm_pred = svm.predict(X_test_scaled)
svm_acc = accuracy_score(y_test, svm_pred)

# -------------------------
# Print results
# -------------------------
print("\n=== ACCURACIES ===")
print(f"Logistic Regression: {log_acc:.4f}")
print(f"GDA (Gaussian NB):  {gda_acc:.4f}")
print(f"SVM (RBF kernel):   {svm_acc:.4f}")

print("\n=== CONFUSION MATRICES ===")
print("\nLogistic Regression:\n", confusion_matrix(y_test, log_pred))
print("\nGDA:\n", confusion_matrix(y_test, gda_pred))
print("\nSVM:\n", confusion_matrix(y_test, svm_pred))

print("\n=== CLASSIFICATION REPORT (Best Model) ===")
best = max([("Logistic Regression", log_acc), 
            ("GDA", gda_acc), 
            ("SVM", svm_acc)], key=lambda x: x[1])

print("Best model:", best[0])
if best[0] == "Logistic Regression":
    print(classification_report(y_test, log_pred))
elif best[0] == "GDA":
    print(classification_report(y_test, gda_pred))
else:
    print(classification_report(y_test, svm_pred))
