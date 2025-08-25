import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class MultiOutputModel(nn.Module):
    def __init__(self, n_color_classes, n_type_classes):
        super().__init__()
        self.base_model = models.mobilenet_v2().features  # get mobilenet_v2 feature extract layers
        last_channel = models.mobilenet_v2().last_channel

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.color = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features=last_channel, out_features=n_color_classes)
        )

        self.veh_type = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features=last_channel, out_features=n_type_classes)
        )

    def forward(self, x):
        x = self.base_model(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return {
            "color": self.color(x),
            "type": self.veh_type(x)
        }

    def get_loss(self, net_output, ground_truth):
        color_loss = F.cross_entropy(net_output["color"], ground_truth["color_labels"])
        type_loss = F.cross_entropy(net_output["type"], ground_truth["type_labels"])
        total_loss = color_loss + type_loss
        return total_loss, {"color": color_loss, "type": type_loss}
