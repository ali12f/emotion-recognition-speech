# ============================================================
# TASK 2: EMOTION RECOGNITION FROM SPEECH
# CodeAlpha Machine Learning Internship
# ============================================================

# ── STEP 1: Imports ──────────────────────────────────────────
import os
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings("ignore")

print("✅ All libraries imported successfully!")

# ── STEP 2: Emotion Map from RAVDESS Filename ─────────────────
# RAVDESS filename format: 03-01-[EMOTION]-01-01-01-01.wav
# Emotion digit: 01=neutral, 02=calm, 03=happy, 04=sad,
#                05=angry, 06=fearful, 07=disgust, 08=surprised

emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# ── STEP 3: Feature Extraction (MFCCs) ───────────────────────
def extract_features(file_path, max_pad_len=174):
    """Extract MFCC features from an audio file."""
    try:
        audio, sr = librosa.load(file_path, res_type='kaiser_fast')
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        # Pad or truncate to fixed length
        if mfcc.shape[1] < max_pad_len:
            pad_width = max_pad_len - mfcc.shape[1]
            mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')
        else:
            mfcc = mfcc[:, :max_pad_len]
        return mfcc
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# ── STEP 4: Load Dataset ──────────────────────────────────────
print("\nLoading dataset... (this takes 1-2 minutes)")

dataset_path = "dataset"
features = []
labels = []

for actor_folder in sorted(os.listdir(dataset_path)):
    actor_path = os.path.join(dataset_path, actor_folder)
    if not os.path.isdir(actor_path):
        continue
    for file_name in os.listdir(actor_path):
        if not file_name.endswith(".wav"):
            continue
        file_path = os.path.join(actor_path, file_name)
        # Extract emotion from filename (3rd part)
        parts = file_name.split("-")
        emotion_code = parts[2]
        emotion = emotion_map.get(emotion_code, "unknown")
        # Extract MFCC features
        mfcc = extract_features(file_path)
        if mfcc is not None:
            features.append(mfcc)
            labels.append(emotion)

print(f"✅ Loaded {len(features)} audio files")

# Check class distribution
label_series = pd.Series(labels)
print(f"\nEmotion Distribution:\n{label_series.value_counts()}")

# Plot distribution
plt.figure(figsize=(10, 4))
label_series.value_counts().plot(kind="bar", color="steelblue", edgecolor="black")
plt.title("Emotion Distribution in Dataset")
plt.xlabel("Emotion")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("emotion_distribution.png", dpi=150)
plt.show()
print("Saved: emotion_distribution.png")

# ── STEP 5: Prepare Data ──────────────────────────────────────
X = np.array(features)   # shape: (samples, 40, 174)
print(f"\nFeature shape: {X.shape}")

# Encode labels to numbers
le = LabelEncoder()
y_encoded = le.fit_transform(labels)
y_cat = to_categorical(y_encoded)
num_classes = len(le.classes_)
print(f"Number of emotion classes: {num_classes}")
print(f"Classes: {le.classes_}")

# Reshape for LSTM: (samples, timesteps, features)
X = X.reshape(X.shape[0], X.shape[2], X.shape[1])
# Now shape is (samples, 174, 40)

# ── STEP 6: Train/Test Split ──────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"\nTrain: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

# ── STEP 7: Build LSTM Model ──────────────────────────────────
print("\nBuilding LSTM model...")

model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
    BatchNormalization(),
    Dropout(0.3),

    LSTM(64, return_sequences=False),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation='relu'),
    Dropout(0.3),

    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ── STEP 8: Train the Model ───────────────────────────────────
print("\nTraining model... (this takes a few minutes)")

callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)
]

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=callbacks,
    verbose=1
)

# ── STEP 9: Plot Training History ────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['accuracy'], label='Train Accuracy', color='steelblue')
axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', color='orange')
axes[0].set_title('Model Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

axes[1].plot(history.history['loss'], label='Train Loss', color='steelblue')
axes[1].plot(history.history['val_loss'], label='Val Loss', color='orange')
axes[1].set_title('Model Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig("training_history.png", dpi=150)
plt.show()
print("Saved: training_history.png")

# ── STEP 10: Evaluate the Model ──────────────────────────────
print("\n" + "=" * 50)
print("EVALUATION RESULTS")
print("=" * 50)

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Test Loss: {loss:.4f}")

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

print("\nClassification Report:")
print(classification_report(
    y_true_classes, y_pred_classes,
    target_names=le.classes_
))

# Confusion Matrix
cm = confusion_matrix(y_true_classes, y_pred_classes)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Confusion Matrix — Emotion Recognition")
plt.xlabel("Predicted Emotion")
plt.ylabel("True Emotion")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Saved: confusion_matrix.png")

# ── STEP 11: Save the Model ───────────────────────────────────
model.save("emotion_recognition_model.h5")
print("✅ Model saved: emotion_recognition_model.h5")

# ── STEP 12: Test on a Single Audio File ─────────────────────
def predict_emotion(file_path):
    """Predict emotion from a single audio file."""
    mfcc = extract_features(file_path)
    if mfcc is None:
        return "Could not process file"
    mfcc = mfcc.reshape(1, mfcc.shape[1], mfcc.shape[0])
    prediction = model.predict(mfcc, verbose=0)
    emotion_idx = np.argmax(prediction)
    emotion = le.classes_[emotion_idx]
    confidence = prediction[0][emotion_idx] * 100
    return f"Predicted Emotion: {emotion} (Confidence: {confidence:.2f}%)"

# Test on first file in dataset
first_actor = sorted(os.listdir(dataset_path))[0]
first_file = os.listdir(os.path.join(dataset_path, first_actor))[0]
test_file = os.path.join(dataset_path, first_actor, first_file)
print(f"\nTesting on: {first_file}")
print(predict_emotion(test_file))

print("\n" + "=" * 50)
print("✅ TASK 2 COMPLETE — Emotion Recognition from Speech")
print("=" * 50)