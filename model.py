import torch
import torch.nn as nn
import torchvision.models as models


class ColorMatchModel(nn.Module):

    def __init__(self, model_name="resnet18"):

        super().__init__()

        if model_name == "resnet18":

            backbone = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT
            )

            self.feature_extractor = nn.Sequential(
                *list(backbone.children())[:-1]
            )

            self.feature_size = 512

        elif model_name == "resnet50":

            backbone = models.resnet50(
                weights=models.ResNet50_Weights.DEFAULT
            )

            self.feature_extractor = nn.Sequential(
                *list(backbone.children())[:-1]
            )

            self.feature_size = 2048

        else:

            raise ValueError("Unsupported model")

    def forward(self, x):

        features = self.feature_extractor(x)

        features = torch.flatten(features, 1)

        return features