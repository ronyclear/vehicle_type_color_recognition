import os
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as transforms
from dataset import VeRiDataset, Attributes, mean, std
from model import MultiOutputModel
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, balanced_accuracy_score
from torch.utils.data import DataLoader
import cv2


# 加载保存的模型参数
def checkpoint_load(model, name):
    print("Restoring checkpoint: {}".format(name))
    model.load_state_dict(torch.load(name, map_location="cpu"))
    epoch = int(os.path.splitext(os.path.basename(name))[0].split("-")[1])
    return epoch



# 验证模型
def validate(model, dataloader, logger, iteration, device, checkpoint=None):
    if checkpoint is not None:
        checkpoint_load(model, checkpoint)

    model.eval()
    with torch.no_grad():
        avg_loss = 0
        accuracy_color = 0
        accuracy_type = 0


        for batch in dataloader:
            img = batch["img"]
            target_labels = batch["labels"]
            target_labels = {t: target_labels[t].to(device) for t in target_labels}
            output = model(img.to(device))

            val_train, val_train_losses = model.get_loss(output, target_labels)
            avg_loss += val_train.item()

            batch_accuracy_color, batch_accuracy_type = \
                calculate_metrics(output, target_labels)

            accuracy_color += batch_accuracy_color
            accuracy_type += batch_accuracy_type

        n_samples = len(dataloader)
        avg_loss /= n_samples
        accuracy_color /= n_samples
        accuracy_type /= n_samples

        print('-' * 72)
        print("Validation  loss: {:.4f}, color: {:.4f}, type: {:.4f}\n".format(
            avg_loss, accuracy_color, accuracy_type))

        logger.add_scalar('val_loss', avg_loss, iteration)
        logger.add_scalar('val_accuracy_color', accuracy_color, iteration)
        logger.add_scalar('val_accuracy_type', accuracy_type, iteration)
        model.train()


def visualize_grid(model, dataloader, attributes, device, show_cn_matrices=True, show_images=True, checkpoint=None,
                   show_gt=False):
    if checkpoint is not None:
        checkpoint_load(model, checkpoint)
    model.eval()

    imgs = []
    labels = []
    gt_labels = []
    gt_color_all = []
    gt_gender_all = []
    # gt_article_all = []
    predicted_color_all = []
    predicted_gender_all = []
    # predicted_article_all = []

    accuracy_color = 0
    accuracy_type = 0
    # accuracy_article = 0

    with torch.no_grad():
        for batch in dataloader:
            img = batch['img']
            gt_colors = batch['labels']['color_labels']
            gt_genders = batch['labels']['type_labels']
            # gt_articles = batch['labels']['article_labels']
            output = model(img.to(device))

            batch_accuracy_color, batch_accuracy_type = calculate_metrics(output, batch['labels'])
            accuracy_color += batch_accuracy_color
            accuracy_type += batch_accuracy_type
            # accuracy_article += batch_accuracy_article

            # get the most confident prediction for each image
            _, predicted_colors = output['color'].cpu().max(1)
            _, predicted_genders = output['type'].cpu().max(1)
            # _, predicted_articles = output['article'].cpu().max(1)

            for i in range(img.shape[0]):
                image = np.clip(img[i].permute(1, 2, 0).numpy() * std + mean, 0, 1)

                predicted_color = attributes.color_id_to_name[predicted_colors[i].item()]
                predicted_gender = attributes.type_id_to_name[predicted_genders[i].item()]
                # predicted_article = attributes.article_id_to_name[predicted_articles[i].item()]

                gt_color = attributes.color_id_to_name[gt_colors[i].item()]
                gt_gender = attributes.gender_id_to_name[gt_genders[i].item()]
                # gt_article = attributes.article_id_to_name[gt_articles[i].item()]

                gt_color_all.append(gt_color)
                gt_gender_all.append(gt_gender)
                # gt_article_all.append(gt_article)

                predicted_color_all.append(predicted_color)
                predicted_gender_all.append(predicted_gender)
                # predicted_article_all.append(predicted_article)

                imgs.append(image)
                labels.append("{}\n{}".format(predicted_gender, predicted_color))
                gt_labels.append("{}\n{}".format(gt_gender, gt_color))

    if not show_gt:
        n_samples = len(dataloader)
        print("\nAccuracy:\ncolor: {:.4f}, gender: {:.4f}".format(
            accuracy_color / n_samples,
            accuracy_type / n_samples))
            # accuracy_article / n_samples))

    # Draw confusion matrices
    if show_cn_matrices:
        # color
        cn_matrix = confusion_matrix(
            y_true=gt_color_all,
            y_pred=predicted_color_all,
            labels=attributes.color_labels,
            normalize='true')
        ConfusionMatrixDisplay(cn_matrix, display_labels=attributes.color_labels).plot(include_values=False, xticks_rotation='vertical')
        plt.title("Colors")
        plt.tight_layout()
        # plt.show()
        plt.savefig("./color_c.png")

        # gender
        cn_matrix = confusion_matrix(
            y_true=gt_gender_all,
            y_pred=predicted_gender_all,
            labels=attributes.gender_labels,
            normalize='true')
        ConfusionMatrixDisplay(cn_matrix, display_labels=attributes.gender_labels).plot(
            xticks_rotation='horizontal')
        plt.title("Genders")
        plt.tight_layout()
        # plt.show()
        plt.savefig("./gender_c.png")

        # Uncomment code below to see the article confusion matrix (it may be too big to display)
        # cn_matrix = confusion_matrix(
        #     y_true=gt_article_all,
        #     y_pred=predicted_article_all,
        #     labels=attributes.article_labels,
        #     normalize='true')
        plt.rcParams.update({'font.size': 1.8})
        plt.rcParams.update({'figure.dpi': 300})
        # ConfusionMatrixDisplay(cn_matrix, display_labels=attributes.article_labels).plot(
        #     include_values=False, xticks_rotation='vertical')
        plt.rcParams.update({'figure.dpi': 100})
        plt.rcParams.update({'font.size': 5})
        # plt.title("Article types")
        # plt.show()
        # plt.savefig("./article_c.png")

    if show_images:
        labels = gt_labels if show_gt else labels
        title = "Ground truth labels" if show_gt else "Predicted labels"
        n_cols = 5
        n_rows = 3
        fig, axs = plt.subplots(n_rows, n_cols, figsize=(10, 10))
        axs = axs.flatten()
        for img, ax, label in zip(imgs, axs, labels):
            ax.set_xlabel(label, rotation=0)
            ax.get_xaxis().set_ticks([])
            ax.get_yaxis().set_ticks([])
            ax.imshow(img)
        plt.suptitle(title)
        plt.tight_layout()
        # plt.show()
        plt.savefig("./image.png")

    model.train()


def calculate_metrics(output, target):
    _, predicted_color = output["color"].cpu().max(1)
    gt_color = target["color_labels"].cpu()

    _, predicted_gender = output['type'].cpu().max(1)
    gt_gender = target['type_labels'].cpu()

    # _, predicted_article = output['article'].cpu().max(1)
    # gt_article = target['article_labels'].cpu()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        accuracy_color = balanced_accuracy_score(y_true=gt_color.numpy(), y_pred=predicted_color.numpy())
        accuracy_gender = balanced_accuracy_score(y_true=gt_gender.numpy(), y_pred=predicted_gender.numpy())

    return accuracy_color, accuracy_gender


if __name__ == '__main__':
    checkpoint_path = r"F:\codeProject\1deeplearning\multi_label_image_classification\checkpoints\2025-08-22_17-23\checkpoint-000050.pth"
    annotation_path = r"F:\dataset\archive\styles.csv\styles.csv"
    device = "cuda"

    device = torch.device("cuda" if torch.cuda.is_available() and device == 'cuda' else "cpu")
    print(f"Device is {device}")
    # attributes variable contains labels for the categories in the dataset and mapping between string names and IDs
    attributes = Attributes(annotation_path)

    # during validation we use only tensor and normalization transforms
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    val_path = r"F:\dataset\archive\val.csv"
    test_dataset = VeRiDataset(val_path, attributes, val_transform)
    test_dataloader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=8)

    model = MultiOutputModel(n_color_classes=attributes.num_colors, n_gender_classes=attributes.num_genders,
                             n_article_classes=attributes.num_articles).to(device)

    # Visualization of the trained model
    visualize_grid(model, test_dataloader, attributes, device, checkpoint=checkpoint_path)