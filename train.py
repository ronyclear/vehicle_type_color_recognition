import os
from datetime import datetime

import torch
import torchvision.transforms as transforms
from dataset import VeRiDataset, Attributes, mean, std
from test import calculate_metrics, validate
from model import MultiOutputModel
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import warnings

warnings.filterwarnings("ignore")


def get_cur_time():
    return datetime.strftime(datetime.now(), "%Y-%m-%d_%H-%M")


def checkpoint_save(model, name, epoch):
    f = os.path.join(name, "checkpoint-{:06d}.pth".format(epoch))
    torch.save(model.state_dict(), f)
    print("Saved checkpoint:", f)


def train():
    device = "cuda"

    start_epoch = 1
    N_epochs = 50
    batch_size = 8
    num_workers = 8
    device = torch.device("cuda" if torch.cuda.is_available() and device == "cuda" else "cpu")
    print("Device is: ", device, ", cuda valiable:", torch.cuda.is_available())

    attributes = Attributes()

    # data augment
    train_transform = transforms.Compose([
        transforms.Resize((150, 150)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0),
        transforms.RandomAffine(degrees=20, translate=(0.1, 0.1), scale=(0.8, 1.2), shear=None, resample=False,
                                fillcolor=(255, 255, 255)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    val_transform = transforms.Compose([
        transforms.Resize((150, 150)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])
    # get dataloader
    train_file_path = r"F:\dataset\VERI\train.json"
    train_dataset = VeRiDataset(train_file_path, attributes, train_transform)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    val_file_path = r"F:\dataset\VERI\val.json"
    val_dataset = VeRiDataset(val_file_path, attributes, val_transform)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # initialize network
    model = MultiOutputModel(n_color_classes=attributes.num_colors, n_type_classes=attributes.num_types).to(device)

    # initialize optimizer
    optimizer = torch.optim.Adam(model.parameters())

    logdir = os.path.join("./logs/", get_cur_time())
    savedir = os.path.join("./checkpoints/", get_cur_time())
    os.makedirs(logdir, exist_ok=True)
    os.makedirs(savedir, exist_ok=True)
    logger = SummaryWriter(logdir)

    n_train_samples = len(train_dataloader)
    print("Starting training!")
    for epoch in range(start_epoch, N_epochs + 1):
        total_loss = 0
        accuracy_color = 0
        accuracy_type = 0
        for batch in train_dataloader:
            # 将梯度置为0
            optimizer.zero_grad()
            img = batch["img"]
            target_labels = batch["labels"]
            target_labels = {t: target_labels[t].to(device) for t in target_labels}
            output = model(img.to(device))

            loss_train, losses_train = model.get_loss(output, target_labels)
            total_loss += loss_train.item()

            batch_accuracy_color, batch_accuracy_gender = calculate_metrics(output, target_labels)

            accuracy_color += batch_accuracy_color
            accuracy_type += batch_accuracy_gender

            loss_train.backward()
            optimizer.step()
        print("Accuracy of epoch {:4d}, loss: {:.4f}, color: {:.4f}, type: {:.4f}".format(
            epoch,
            total_loss / n_train_samples,
            accuracy_color / n_train_samples,
            accuracy_type / n_train_samples))
        logger.add_scalar('train_loss', total_loss / n_train_samples, epoch)
        if epoch % 5 == 0:
            validate(model, val_dataloader, logger, epoch, device)

        if epoch % 50 == 0:
            checkpoint_save(model, savedir, epoch)


if __name__ == "__main__":
    train()
