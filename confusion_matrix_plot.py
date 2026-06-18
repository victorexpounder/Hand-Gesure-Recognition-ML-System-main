import numpy as np
import matplotlib.pyplot as plt

cm = np.load("base_confusion_matrix.npy")


plt.figure(figsize=(12,10))

plt.imshow(cm)

plt.title("Base CNN Confusion Matrix")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.colorbar()

plt.savefig("base_confusion_matrix.png")

plt.show()