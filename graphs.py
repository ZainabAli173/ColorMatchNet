import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load CSV
df = pd.read_csv("comparison_results.csv")

correct = len(df[df["decision"] == "Correct"])
wrong = len(df[df["decision"] == "Wrong"])

plt.figure(figsize=(5,5))
plt.bar(["Correct", "Wrong"], [correct, wrong])

plt.title("Prediction Results")
plt.xlabel("Decision")
plt.ylabel("Number of Images")

plt.show()

plt.figure(figsize=(8,5))
plt.hist(df["similarity"], bins=20)

plt.title("Similarity Score Distribution")
plt.xlabel("Similarity Score (%)")
plt.ylabel("Number of Images")

plt.show()

cm = confusion_matrix(
    df["actual"],
    df["prediction"],
    labels=["PASS", "FAIL"]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["PASS", "FAIL"]
)

disp.plot()

plt.title("Confusion Matrix")

plt.show()