import tensorflow as tf
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# =====================================================
# LOAD DATASET
# =====================================================

DATA_FILE = "gestures.csv"

data = np.loadtxt(DATA_FILE, delimiter=",")

X = data[:, 1:]
y = data[:, 0].astype(int)

print("Dataset Shape:", X.shape)
print("Number of Classes:", len(np.unique(y)))

# =====================================================
# TRAIN / VALIDATION / TEST SPLIT
# =====================================================

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.20,
    random_state=42,
    stratify=y_train_val
)

print("\nDataset Split")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

NUM_CLASSES = len(np.unique(y))

# =====================================================
# BASE CNN MODEL
# =====================================================

def build_base_model():

    model = tf.keras.Sequential([

        tf.keras.layers.Input(shape=(63,)),

        tf.keras.layers.Reshape((63, 1)),

        tf.keras.layers.Conv1D(
            filters=64,
            kernel_size=3,
            activation='relu'
        ),

        tf.keras.layers.MaxPooling1D(2),

        tf.keras.layers.Conv1D(
            filters=128,
            kernel_size=3,
            activation='relu'
        ),

        tf.keras.layers.MaxPooling1D(2),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            128,
            activation='relu'
        ),

        tf.keras.layers.Dense(
            NUM_CLASSES,
            activation='softmax'
        )

    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=[
            'accuracy',
        ]
    )

    return model


# =====================================================
# ENHANCED CNN MODEL
# =====================================================

def build_enhanced_model():

    model = tf.keras.Sequential([

        tf.keras.layers.Input(shape=(63,)),

        tf.keras.layers.Reshape((63, 1)),

        tf.keras.layers.Conv1D(
            filters=64,
            kernel_size=3,
            activation='relu'
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.MaxPooling1D(2),

        tf.keras.layers.Conv1D(
            filters=128,
            kernel_size=3,
            activation='relu'
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.MaxPooling1D(2),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            128,
            activation='relu'
        ),

        tf.keras.layers.Dropout(0.30),

        tf.keras.layers.Dense(
            NUM_CLASSES,
            activation='softmax'
        )

    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=[
            'accuracy',
        ]
    )

    return model


# =====================================================
# TRAIN BASE MODEL
# =====================================================

print("\nTraining Base CNN...")

base_model = build_base_model()

history_base = base_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    verbose=1
)

base_model.save("base_model.h5")

pd.DataFrame(
    history_base.history
).to_csv(
    "base_history.csv",
    index=False
)

print("Base CNN Saved")


# =====================================================
# TRAIN ENHANCED MODEL
# =====================================================

print("\nTraining Enhanced CNN...")

enhanced_model = build_enhanced_model()

history_enhanced = enhanced_model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    verbose=1
)

enhanced_model.save("enhanced_model.h5")

pd.DataFrame(
    history_enhanced.history
).to_csv(
    "enhanced_history.csv",
    index=False
)

print("Enhanced CNN Saved")


# =====================================================
# TEST EVALUATION
# =====================================================

print("\nEvaluating Base CNN...")

base_results = base_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nEvaluating Enhanced CNN...")

enhanced_results = enhanced_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

# =====================================================
# PREDICTIONS
# =====================================================

base_pred_probs = base_model.predict(X_test)
base_pred = np.argmax(base_pred_probs, axis=1)

enhanced_pred_probs = enhanced_model.predict(X_test)
enhanced_pred = np.argmax(enhanced_pred_probs, axis=1)

# =====================================================
# CONFUSION MATRICES
# =====================================================

base_cm = confusion_matrix(
    y_test,
    base_pred
)

enhanced_cm = confusion_matrix(
    y_test,
    enhanced_pred
)

np.save("base_confusion_matrix.npy", base_cm)
np.save("enhanced_confusion_matrix.npy", enhanced_cm)

# =====================================================
# METRICS TABLE
# =====================================================

results = pd.DataFrame({

    "Model": [
        "Base CNN",
        "Enhanced CNN"
    ],

    "Accuracy": [
        accuracy_score(y_test, base_pred),
        accuracy_score(y_test, enhanced_pred)
    ],

    "Precision": [
        precision_score(
            y_test,
            base_pred,
            average='weighted'
        ),
        precision_score(
            y_test,
            enhanced_pred,
            average='weighted'
        )
    ],

    "Recall": [
        recall_score(
            y_test,
            base_pred,
            average='weighted'
        ),
        recall_score(
            y_test,
            enhanced_pred,
            average='weighted'
        )
    ],

    "F1 Score": [
        f1_score(
            y_test,
            base_pred,
            average='weighted'
        ),
        f1_score(
            y_test,
            enhanced_pred,
            average='weighted'
        )
    ]

})

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

print(results)

results.to_csv(
    "model_comparison.csv",
    index=False
)

# =====================================================
# CLASSIFICATION REPORT
# =====================================================

with open(
    "enhanced_classification_report.txt",
    "w"
) as f:

    f.write(
        classification_report(
            y_test,
            enhanced_pred
        )
    )

print("\nAll files generated successfully.")