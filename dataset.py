import csv
import json

import numpy as np
import cv2
import os
from PIL import Image
from torch.utils.data import Dataset
import torch

# RGB三通道的均值和标准差
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]


class Attributes():
    def __init__(self):
        self.color_id_to_name = {0: "yellow", 1: "orange", 2: "green", 3: "gray", 4: "red", 5: "blue", 6: "white",
                                 7: "golden", 8: "brown", 9: "black"}
        self.type_id_to_name = {0: "sedan", 1: "suv", 2: "van", 3: "hatchback", 4: "mpv", 5: "pickup", 6: "bus",
                                7: "truck", 8: "estate"}
        self.color_name_to_id = {val: key for key, val in self.color_id_to_name.items()}
        self.type_name_to_id = {val: key for key, val in self.type_id_to_name.items()}

        self.num_colors = len(self.color_id_to_name)
        self.num_types = len(self.type_id_to_name)


class VeRiDataset(Dataset):
    def __init__(self, annotation_path, attributes, transform=None):
        super().__init__()  # 继承Dataset的init

        self.transform = transform
        self.attr = attributes

        self.data = []
        self.color_labels = []
        self.type_labels = []

        img_base_dir = r"F:\dataset\VERI\image"
        with open(annotation_path, "r") as f:
            data_list = json.load(f)
            for obj in data_list:
                # image dir
                img_name = obj["imageName"]
                img_dir = os.path.join(img_base_dir, img_name)
                if os.path.exists(img_dir):
                    self.data.append(img_dir)
                    self.color_labels.append(int(obj["colorID"])-1)
                    self.type_labels.append(int(obj["typeID"])-1)
        print(len(self.data))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data[idx]
        img = Image.open(img_path)
        # 数据增强
        if self.transform:
            img = self.transform(img)
        dict_data = {
            "img": img,
            "labels": {
                "type_labels": self.type_labels[idx],
                "color_labels": self.color_labels[idx]
            }
        }
        return dict_data


if __name__ == "__main__":
    attr = Attributes()
    train_file_path = r"F:\dataset\VERI\train.json"
    veri = VeRiDataset(train_file_path, attr)







