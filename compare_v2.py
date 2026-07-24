import os
import torch
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F

import torchvision.models as models


# ===============================
# Device
# ===============================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===============================
# Dataset Paths
# ===============================

base_path = r"E:\ColorSenseNet-A Benchmark Dataset for Color Similarity Learning - Part A\output_1"


# ===============================
# Load Model
# ===============================

model = models.resnet18(
    weights=None
)
model.fc = torch.nn.Linear(512, 2)

checkpoint = torch.load(
    "checkpoint.pth",
    map_location=device
)

state_dict = checkpoint["model_state_dict"]

new_state_dict = {}

for key, value in state_dict.items():
    new_key = key.replace("model.", "")
    new_state_dict[new_key] = value

model.load_state_dict(new_state_dict)
# Remove classification layer
model.fc = torch.nn.Identity()
model.to(device)
model.eval()

print("Model checkpoint loaded successfully")

# ===============================
# Feature Extraction Function
# ===============================

def extract_features(image_path):

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0).to(device)

    with torch.no_grad():

        features = model(image)

    return features.squeeze()

# ===============================
# Image Transform
# ===============================

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# ===============================
# Match Category
# ===============================

def get_match_category(score):

    if score >= 95:
        return "Perfect Match"

    elif score >= 90:
        return "Excellent Match"

    elif score >= 85:
        return "Good Match"

    elif score >= 80:
        return "Poor Match"

    else:
        return "Very Poor Match"

# ===============================
# Dataset Check
# ===============================

folders = os.listdir(base_path)

print("Total folders:", len(folders))

print("Sample folders:")
for f in folders[:5]:
    print(f)


# ===============================
# Full Dataset Evaluation
# ===============================

threshold = 96.4

all_scores = []
all_actual = []
import csv

results = []

total_images = 0
correct_predictions = 0

for folder in folders:

    folder_path = os.path.join(base_path, folder)

    sample_path = os.path.join(folder_path, "sample.jpg")

    sample_features = extract_features(sample_path)


    # PASS images

    pass_folder = os.path.join(folder_path, "PASS")

    for img_name in os.listdir(pass_folder):

        img_path = os.path.join(pass_folder, img_name)

        img_features = extract_features(img_path)

        similarity = F.cosine_similarity(
            sample_features.unsqueeze(0),
            img_features.unsqueeze(0)
        )

        score = similarity.item() * 100

        print(img_name, round(score, 2))

        all_scores.append(score)
        all_actual.append("PASS")

        prediction = "PASS" if score >= threshold else "FAIL"

        if score >= 98:
            confidence = "High"
        elif score >= 94:
            confidence = "Review Needed"
        else:
            confidence = "Low"

        category = get_match_category(score)
        decision = "Correct" if prediction == "PASS" else "Wrong"
        threshold_status = "Above Threshold" if score >= threshold else "Below Threshold"

        results.append({
            "folder": folder,
            "image": img_name,
            "actual": "PASS",
            "similarity": round(score, 2),
            "category": category,
            "confidence": confidence,
            "prediction": prediction,
            "decision": decision,
            "threshold": threshold,
            "threshold_status": threshold_status
        })

        if prediction == "PASS":
            correct_predictions += 1

        total_images += 1
    # FAIL images

    fail_folder = os.path.join(folder_path, "FAIL")

    for img_name in os.listdir(fail_folder):

        img_path = os.path.join(fail_folder, img_name)

        img_features = extract_features(img_path)

        similarity = F.cosine_similarity(
            sample_features.unsqueeze(0),
            img_features.unsqueeze(0)
        )
        score = similarity.item() * 100
        print(img_name, round(score, 2))

        all_scores.append(score)
        all_actual.append("FAIL")

        prediction = "FAIL" if score < threshold else "PASS"

        if score >= 98:
            confidence = "High"
        elif score >= 94:
            confidence = "Review Needed"
        else:
            confidence = "Low"

        category = get_match_category(score)
        decision = "Correct" if prediction == "FAIL" else "Wrong"
        threshold_status = "Above Threshold" if score >= threshold else "Below Threshold"


        results.append({
            "folder": folder,
            "image": img_name,
            "actual": "FAIL",
            "similarity": round(score, 2),
            "category": category,
            "confidence": confidence,
            "prediction": prediction,
            "decision": decision,
            "threshold": threshold,
            "threshold_status": threshold_status
        })

        if prediction == "FAIL":
            correct_predictions += 1

        total_images += 1

accuracy = (correct_predictions / total_images) * 100

print("\n========================================")
print("      ColorMatchNet Evaluation Report")
print("========================================")
print(f"Threshold Used      : {threshold:.1f}%")
print(f"Total Images        : {total_images}")
print(f"Correct Predictions : {correct_predictions}")
print(f"Wrong Predictions   : {total_images - correct_predictions}")
print(f"Accuracy            : {accuracy:.2f}%")
print("========================================")
# ===============================
# Save CSV Report
# ===============================

with open("comparison_results.csv", "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "folder",
            "image",
            "actual",
            "similarity",
            "category",
            "confidence",
            "prediction",
            "decision",
            "threshold",
            "threshold_status"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print("CSV saved successfully")




# ===============================
# Find Best Threshold
# ===============================

best_accuracy = 0
best_threshold = 0

for t in [x / 10 for x in range(900, 1001)]:

    correct = 0

    for score, actual in zip(all_scores, all_actual):

        if score >= t:
            prediction = "PASS"
        else:
            prediction = "FAIL"

        if prediction == actual:
            correct += 1

    acc = (correct / len(all_actual)) * 100

    if acc > best_accuracy:
        best_accuracy = acc
        best_threshold = t


print(f"Best Threshold      : {best_threshold:.1f}%")
print(f"Best Accuracy       : {best_accuracy:.2f}%")
print("========================================")

# ===============================
# Wrong Predictions
# ===============================

wrong_predictions = []

for item in results:

    if item["actual"] != item["prediction"]:
        wrong_predictions.append(item)


print("===============================")
print("Wrong Predictions:", len(wrong_predictions))

print("First 10 Wrong Predictions:")

for item in wrong_predictions[:10]:
    print(item)

print("===============================")


# ===============================
# Confusion Matrix
# ===============================

from sklearn.metrics import confusion_matrix, classification_report

actual_labels = []
predicted_labels = []

for item in results:
    actual_labels.append(item["actual"])
    predicted_labels.append(item["prediction"])


cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=["PASS", "FAIL"]
)

print("===============================")
print("Confusion Matrix")
print(cm)

print("===============================")
print("Classification Report")

print(
    classification_report(
        actual_labels,
        predicted_labels
    )
)