import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class ColorDataset(Dataset):

    def __init__(self, root_dir):

        self.samples = []

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

        # output_1, output_2, ...
        for output_folder in os.listdir(root_dir):

            output_path = os.path.join(root_dir, output_folder)

            if not os.path.isdir(output_path):
                continue

            # Hue_H folders
            for hue_folder in os.listdir(output_path):

                hue_path = os.path.join(output_path, hue_folder)

                if not os.path.isdir(hue_path):
                    continue

                # PASS and FAIL
                for label_folder in ["PASS", "FAIL"]:

                    folder_path = os.path.join(
                        hue_path,
                        label_folder
                    )

                    if not os.path.exists(folder_path):
                        continue

                    label = 1 if label_folder == "PASS" else 0

                    for img in os.listdir(folder_path):

                        if img.lower().endswith((".jpg", ".jpeg", ".png")):

                            img_path = os.path.join(
                                folder_path,
                                img
                            )

                            self.samples.append(
                                (img_path, label)
                            )

        print("Total Images:", len(self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        img_path, label = self.samples[index]

        image = Image.open(img_path).convert("RGB")

        image = self.transform(image)

        return image, label