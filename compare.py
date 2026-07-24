import os
import torch
from PIL import Image
import torchvision.transforms as transforms

import torchvision.models as models


# ===============================
# Device
# ===============================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===============================
# ===============================
# ===============================
# Load Trained ResNet18 Model
# ===============================

model = models.resnet18()

model.fc = torch.nn.Linear(
    512,
    2
)

checkpoint = torch.load(
    "checkpoint.pth",
    map_location=device
)

state_dict = checkpoint["model_state_dict"]

# Remove "model." prefix from keys
new_state_dict = {}

for key, value in state_dict.items():
    new_key = key.replace("model.", "")
    new_state_dict[new_key] = value


model.load_state_dict(
    new_state_dict
)

# Remove classification layer
model.fc = torch.nn.Identity()
model.to(device)
model.eval()

print("Model checkpoint loaded successfully")
# ===============================
# Image Transform
# ===============================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ===============================
# Dataset Paths
# ===============================


output_folder = r"E:\ColorSenseNet-A Benchmark Dataset for Color Similarity Learning - Part A\output_1"
base_path = r"E:\ColorSenseNet-A Benchmark Dataset for Color Similarity Learning - Part A\output_1\Hue_H0"

sample_path = os.path.join(base_path, "sample.jpg")
pass_folder = os.path.join(base_path, "PASS")
fail_folder = os.path.join(base_path, "FAIL")


hue_folders = []

for folder in os.listdir(output_folder):

    folder_path = os.path.join(output_folder, folder)

    if os.path.isdir(folder_path) and folder.startswith("Hue_"):
        hue_folders.append(folder)

print("\nHue Folders Found:")
print(hue_folders)


# ===============================
# Check Files
# ===============================

print("=" * 50)
print("ColorMatchNet Comparison")
print("=" * 50)

print("Sample Image:")
print(sample_path)

print("\nPASS Images:", len(os.listdir(pass_folder)))
print("FAIL Images:", len(os.listdir(fail_folder)))

print("=" * 50)


# ===============================
# Feature Extraction
# ===============================

def extract_features(image_path):

    image = Image.open(image_path).convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        features = model(image)

    return features



# ===============================
# Extract Sample Features
# ===============================

sample_features = extract_features(sample_path)

print("Sample Feature Mean:",
      sample_features.mean().item())

print("Sample Feature Std:",
      sample_features.std().item())


# ===============================
# Distance to Similarity %
# ===============================

# ===============================
# Convert Distance to Similarity %
# ===============================

def calculate_similarity(distance):

    max_distance = 71.06   # PASS + FAIL dono ka maximum distance

    similarity = (1 - (distance / max_distance)) * 100

    similarity = max(0, min(100, similarity))

    return similarity


# ===============================
# Similarity Category
# ===============================

def get_category(distance):

    if distance <= 1:
        return "Perfect Match"

    elif distance <= 3:
        return "Excellent Match"

    elif distance <= 7:
        return "Good Match"

    elif distance <= 15:
        return "Average Match"

    else:
        return "Poor Match"

# ===============================
# # ===============================
# Compare PASS Images
# ===============================

results = []


for img in os.listdir(pass_folder):

    if img.lower().endswith((".jpg", ".jpeg", ".png")):

        img_path = os.path.join(pass_folder, img)

        img_features = extract_features(img_path)


        print(
            img,
            "Mean:",
            img_features.mean().item(),
            "Std:",
            img_features.std().item()
        )


        # Euclidean Distance
        distance = torch.norm(
            sample_features - img_features
        )


        score = distance.item()


        results.append((img, score))



# ===============================
# Sort PASS Results
# Small Distance = Similar Image
# ===============================

results = sorted(
    results,
    key=lambda x: x[1]
)



# ===============================
# # ===============================
# Show Top Similar PASS Images
# ===============================

print("\nTop Similar PASS Images")
print("=" * 50)


for img, score in results[:10]:

    similarity = calculate_similarity(score)

    category = get_category(score)

    print("Image :", img)
    print("Distance :", round(score, 4))
    print("Similarity :", round(similarity, 2), "%")
    print("Category :", category)
    print("-" * 40)


# ===============================
# Compare FAIL Images
# ===============================

fail_results = []


for img in os.listdir(fail_folder):

    if img.lower().endswith((".jpg", ".jpeg", ".png")):

        img_path = os.path.join(fail_folder, img)

        img_features = extract_features(img_path)


        # Euclidean Distance
        distance = torch.norm(
            sample_features - img_features
        )


        score = distance.item()


        fail_results.append((img, score))



# ===============================
# Sort FAIL Results
# Small Distance = Similar Image
# ===============================

fail_results = sorted(
    fail_results,
    key=lambda x: x[1]
)



## ===============================
# Show Top Similar FAIL Images
# ===============================

print("\nTop Similar FAIL Images")
print("=" * 50)


for img, score in fail_results[:10]:

    similarity = calculate_similarity(score)

    category = get_category(score)

    print("Image :", img)
    print("Distance :", round(score, 4))
    print("Similarity :", round(similarity, 2), "%")
    print("Category :", category)
    print("-" * 40)



# ===============================
# Distance Range Analysis
# ===============================

print("\nPASS Distance Range")
print("Minimum:", results[0][1])
print("Maximum:", results[-1][1])


print("\nFAIL Distance Range")
print("Minimum:", fail_results[0][1])
print("Maximum:", fail_results[-1][1])


# ===============================
# Automatic Threshold
# ===============================

threshold = 7.2

print("\nUsing Best Threshold")
print("Threshold :", threshold)

# ===============================
# Accuracy Calculation
# ===============================

correct = 0
total = 0

# PASS images
for img, distance in results:
    prediction = "PASS" if distance <= threshold else "FAIL"

    if prediction == "PASS":
        correct += 1

    total += 1

# FAIL images
for img, distance in fail_results:
    prediction = "PASS" if distance <= threshold else "FAIL"

    if prediction == "FAIL":
        correct += 1

    total += 1

accuracy = (correct / total) * 100

print("\nModel Accuracy")
print(f"Correct Predictions : {correct}/{total}")
print(f"Accuracy : {accuracy:.2f}%")

# ===============================
# Confusion Matrix
# ===============================

TP = 0   # PASS predicted as PASS
FN = 0   # PASS predicted as FAIL
TN = 0   # FAIL predicted as FAIL
FP = 0   # FAIL predicted as PASS

# PASS Images
for img, distance in results:

    if distance <= threshold:
        TP += 1
    else:
        FN += 1

# FAIL Images
for img, distance in fail_results:

    if distance <= threshold:
        FP += 1
    else:
        TN += 1

print("\nConfusion Matrix")
print("=" * 40)
print("True Positive  (PASS -> PASS):", TP)
print("False Negative (PASS -> FAIL):", FN)
print("False Positive (FAIL -> PASS):", FP)
print("True Negative  (FAIL -> FAIL):", TN)

