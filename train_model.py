# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

print("="*50)
print("🌾 Crop Recommendation Model Training")
print("="*50)

# 1. Load dataset
print("\n[1/5] Loading dataset...")
data = pd.read_csv('Crop_recommendation.csv')
print(f"      Dataset shape: {data.shape}")
print(f"      Columns: {list(data.columns)}")

# 2. Preprocess data
print("\n[2/5] Preprocessing data...")
X = data.drop('label', axis=1)
y = data['label']

# Encode crop labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
crop_classes = label_encoder.classes_
print(f"      Number of crops: {len(crop_classes)}")
print(f"      Crops: {list(crop_classes)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"      Training samples: {X_train.shape[0]}")
print(f"      Testing samples: {X_test.shape[0]}")

# 3. Train Random Forest
print("\n[3/5] Training Random Forest model...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
print("      Model trained successfully.")

# 4. Evaluate model
print("\n[4/5] Evaluating model performance...")

# Training accuracy
train_acc = accuracy_score(y_train, rf_model.predict(X_train))
test_acc = accuracy_score(y_test, rf_model.predict(X_test))

print(f"      Training accuracy: {train_acc:.4f} ({train_acc*100:.2f}%)")
print(f"      Testing accuracy:  {test_acc:.4f} ({test_acc*100:.2f}%)")

# Cross-validation
cv_scores = cross_val_score(rf_model, X, y_encoded, cv=10)
print(f"      10-fold CV mean:  {cv_scores.mean():.4f} ({cv_scores.mean()*100:.2f}%)")
print(f"      CV std:           {cv_scores.std():.4f}")

# Detailed classification report
print("\n      Classification Report (Test Set):")
y_pred = rf_model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=crop_classes))

# Feature importance
print("\n      Feature Importances:")
importances = rf_model.feature_importances_
for name, imp in zip(X.columns, importances):
    print(f"      - {name}: {imp:.4f}")

# 5. Save model and encoder
print("\n[5/5] Saving model files...")
with open('models/crop_rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
with open('models/label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

print("      ✅ Model saved to 'models/crop_rf_model.pkl'")
print("      ✅ Label encoder saved to 'models/label_encoder.pkl'")

print("\n" + "="*50)
print("🎉 Training completed successfully!")
print("="*50)
