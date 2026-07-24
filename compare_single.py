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
# Single Image Paths
# ===============================

print("========================================")
print("     ColorMatchNet - Single Comparison")
print("========================================")

sample_path = input("Enter Sample Image Path: ").strip('"')
test_path = input("Enter Test Image Path: ").strip('"')


if not os.path.exists(sample_path):
    print("❌ Sample image not found!")
    exit()

if not os.path.exists(test_path):
    print("❌ Test image not found!")
    exit()



threshold = 96.4


# ===============================
# Compare Images
# ===============================

sample_features = extract_features(sample_path)
test_features = extract_features(test_path)

similarity = F.cosine_similarity(
    sample_features.unsqueeze(0),
    test_features.unsqueeze(0)
)

score = similarity.item() * 100

prediction = "PASS" if score >= threshold else "FAIL"

if score >= 98:
    confidence = "High"
elif score >= 94:
    confidence = "Review Needed"
else:
    confidence = "Low"

category = get_match_category(score)

threshold_status = (
    "Above Threshold"
    if score >= threshold
    else "Below Threshold"
)

decision = "User Comparison"



# ===============================
# Final Result
# ===============================

print("\n========================================")
print("        ColorMatchNet Result")
print("========================================")
print("Sample Image      :", os.path.basename(sample_path))
print("Test Image        :", os.path.basename(test_path))
print("----------------------------------------")
print(f"Similarity Score  : {score:.2f}%")
print("Category          :", category)
print("Confidence        :", confidence)
print(f"Threshold Used    : {threshold:.1f}%")
print("Threshold Status  :", threshold_status)
print("Prediction        :", prediction)
print("Decision          :", decision)
print("========================================")