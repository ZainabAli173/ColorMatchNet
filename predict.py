import sys
import torch
from PIL import Image
import torchvision.transforms as transforms

from model import ColorMatchModel

# ===============================
# Device
# ===============================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===============================
# Load Model
# ===============================

model = ColorMatchModel()
model.load_state_dict(torch.load("color_match_model.pth", map_location=device))
model.to(device)
model.eval()

# ===============================
# Image Transform
# ===============================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ===============================
# Get Image Path
# ===============================

if len(sys.argv) < 2:
    print("Usage: python predict.py image_path")
    exit()

image_path = sys.argv[1]

# ===============================
# Load Image
# ===============================

image = Image.open(image_path).convert("RGB")
image = transform(image)
image = image.unsqueeze(0).to(device)

# ===============================
# Prediction
# ===============================

classes = ["FAIL", "PASS"]

with torch.no_grad():

    outputs = model(image)

    probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted = torch.max(probabilities, 1)

prediction = classes[predicted.item()]
confidence = confidence.item() * 100

# ===============================
# Match Result
# ===============================

if prediction == "PASS":

    match_score = confidence

    if match_score >= 95:
        category = "Perfect Match"
        stars = "★★★★★"

    elif match_score >= 90:
        category = "Excellent Match"
        stars = "★★★★☆"

    elif match_score >= 85:
        category = "Good Match"
        stars = "★★★☆☆"

    elif match_score >= 80:
        category = "Average Match"
        stars = "★★☆☆☆"

    else:
        category = "Poor Match"
        stars = "★☆☆☆☆"

else:

    match_score = 100 - confidence

    category = "Failed Match"
    stars = "✖✖✖✖✖"

# ===============================
# Display Result
# ===============================

print("\n" + "=" * 45)
print("         Color MatchNet Prediction")
print("=" * 45)

print(f"Prediction        : {prediction}")
print(f"Confidence        : {confidence:.2f}%")
print(f"Color Match Score : {match_score:.2f}%")

print()
print(stars)
print(category)

print("=" * 45)