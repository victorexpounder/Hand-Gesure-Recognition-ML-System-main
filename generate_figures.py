import pandas as pd
import matplotlib.pyplot as plt

# Load history
base = pd.read_csv("base_history.csv")
enhanced = pd.read_csv("enhanced_history.csv")

# ---------------------------------
# BASE ACCURACY
# ---------------------------------

plt.figure(figsize=(8,5))

plt.plot(base["accuracy"], label="Training Accuracy")
plt.plot(base["val_accuracy"], label="Validation Accuracy")

plt.title("Base CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)

plt.savefig("base_accuracy.png")
plt.close()

# ---------------------------------
# BASE LOSS
# ---------------------------------

plt.figure(figsize=(8,5))

plt.plot(base["loss"], label="Training Loss")
plt.plot(base["val_loss"], label="Validation Loss")

plt.title("Base CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.savefig("base_loss.png")
plt.close()

# ---------------------------------
# ENHANCED ACCURACY
# ---------------------------------

plt.figure(figsize=(8,5))

plt.plot(enhanced["accuracy"], label="Training Accuracy")
plt.plot(enhanced["val_accuracy"], label="Validation Accuracy")

plt.title("Enhanced CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)

plt.savefig("enhanced_accuracy.png")
plt.close()

# ---------------------------------
# ENHANCED LOSS
# ---------------------------------

plt.figure(figsize=(8,5))

plt.plot(enhanced["loss"], label="Training Loss")
plt.plot(enhanced["val_loss"], label="Validation Loss")

plt.title("Enhanced CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.savefig("enhanced_loss.png")
plt.close()

# ---------------------------------
# PRECISION
# ---------------------------------

plt.figure(figsize=(8,5))

plt.plot(
    enhanced["precision"],
    label="Training Precision"
)

plt.plot(
    enhanced["val_precision"],
    label="Validation Precision"
)

plt.title("Precision Curve")
plt.xlabel("Epoch")
plt.ylabel("Precision")

plt.legend()
plt.grid(True)

plt.savefig("precision_curve.png")
plt.close()

# ---------------------------------
# RECALL
# ---------------------------------

plt.figure(figsize=(8,5))

plt.plot(
    enhanced["recall"],
    label="Training Recall"
)

plt.plot(
    enhanced["val_recall"],
    label="Validation Recall"
)

plt.title("Recall Curve")
plt.xlabel("Epoch")
plt.ylabel("Recall")

plt.legend()
plt.grid(True)

plt.savefig("recall_curve.png")
plt.close()

print("Graphs Generated")