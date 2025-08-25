import os
import json
import numpy as np
import xml.etree.ElementTree as ET

dataset_path = r"F:\dataset\VERI"


def compile_xml(xml_dir):
    """compile train_label.xml and test_label.xml"""
    with open(xml_dir, "r", encoding="gb2312") as f:
        xml_content = f.read()

    # to ElementTree
    root = ET.fromstring(xml_content)

    # container
    data_list = []
    idx = 0
    for item in root.find("Items").findall("Item"):
        info = {
            "imageName": item.attrib["imageName"],
            "vehicleID": item.attrib["vehicleID"],
            "cameraID": item.attrib["cameraID"],
            "colorID": item.attrib["colorID"],
            "typeID": item.attrib["typeID"]
        }
        idx += 1
        data_list.append(info)
    return data_list


def split_train_val(train_percentage=0.8):
    """split dataset to train and validation"""
    train_xml_path = os.path.join(dataset_path, "train_label.xml")
    val_xml_path = os.path.join(dataset_path, "test_label.xml")
    # combine
    train_label_list = compile_xml(train_xml_path)
    val_label_list = compile_xml(val_xml_path)
    total_label_list = train_label_list + val_label_list

    # random split
    np.random.seed(15)
    indexes = np.random.choice(len(total_label_list), len(total_label_list), replace=False)
    train_data_num = int(train_percentage * len(total_label_list))
    train_indexes = indexes[:train_data_num]
    val_indexes = indexes[train_data_num:]

    train_data = []
    val_data = []
    for ind in train_indexes:
        train_data.append(total_label_list[ind])

    for ind in val_indexes:
        val_data.append(total_label_list[ind])

    # save to json
    save_train_path = os.path.join(dataset_path, "train.json")
    save_val_path = os.path.join(dataset_path, "val.json")
    fw_train = open(save_train_path, "w")
    fw_val = open(save_val_path, "w")
    json.dump(train_data, fw_train)
    json.dump(val_data, fw_val)
    print(
        f"Train and val data saved in {dataset_path}, train dataset length: {len(train_data)},"
        f"val dataset length: {len(val_data)}")


if __name__ == "__main__":
    split_train_val()
