import pandas as pd
import matplotlib.pyplot as plt

results = pd.read_csv(
    "model_comparison.csv"
)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

results.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(10,6)
)

plt.title("Base CNN vs Enhanced CNN")

plt.ylabel("Score")

plt.grid(True)

plt.savefig(
    "model_comparison_chart.png"
)

plt.show()