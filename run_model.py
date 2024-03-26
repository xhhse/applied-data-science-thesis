#!/usr/bin/env python3
import sys
import argparse
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor, v2, AutoAugment, AutoAugmentPolicy, ToPILImage
from einops import repeat, rearrange
from utils import read_split_data, highlight_grid, plot_confusion_matrix
from einops.layers.torch import Rearrange
from tqdm import tqdm
from torchvision.datasets import ImageFolder
from torchvision import transforms
from view_model import generate_animation, generate_videos, visualize_patches
from create_cluster import create_cluster
import matplotlib.pyplot as plt
import numpy as np
import random
from model import ViT, get_logreg_model
import wandb
from PIL import Image
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from get_data import get_data_set, get_classes_transforms


def train(train_dataloader,
          val_dataloader,
          device,
          optimizer,
          model,
          criterion,
          num_epochs,
          batch_size,
          save_path,
          project_name):
    '''
    Function for training and validating
    '''
    wandb.init(project= project_name)
    wandb.watch_called = False
    config = wandb.config
    config.learning_rate = 0.001
    config.batch_size = batch_size
    config.epochs = num_epochs
    config.log_interval = 10
    wandb.watch(model, log = 'all')
    best_score = 0
    epoch_log = {}
    best_epoch = 'NA'
    best_model = 'NA'
    for epoch in range(num_epochs):
        running_loss = 0.0
        running_accurate = 0
        data_loader = tqdm(train_dataloader, file=sys.stdout)
        model.train()
        data_size = len(train_dataloader.dataset)

        for i, data in enumerate(data_loader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_accurate += torch.eq(torch.max(outputs, 1)[1], labels).sum()

            running_loss += loss.item()
            data_loader.desc = f'[tr. ep.  {epoch+1:>3}/{num_epochs}] '\
                + f'loss: {running_loss/(i+1):.3f}, '\
                + f'acc: {running_accurate/(batch_size*(i+1)):.3f}'
        train_acc = running_accurate/(batch_size*(data_size))
        train_loss = running_loss/(data_size)
        # Calculate validation score
        running_verification = 0
        loss_verification = 0
        data_loader = tqdm(val_dataloader, file=sys.stdout)
        model.eval()
        for i, data in enumerate(data_loader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_verification += torch.eq(torch.max(outputs, 1)[1], labels).sum()
            loss_verification += loss.item()
            data_loader.desc = f'[val. ep. {epoch+1:>3}/{num_epochs}] '\
                + f'loss: {loss_verification/(i+1):.3f}, '\
                + f'acc: {running_verification/(batch_size*(i+1)):.3f}'
        val_acc = running_verification/(batch_size*(data_size))
        val_loss = loss_verification/(data_size)
        if val_acc > best_score:
            best_score = val_acc
            torch.save(model.state_dict(), save_path)
            best_model = model.state_dict()
            best_epoch = epoch
            print('Save weights for the model')

        epoch_log[epoch] = {'train_acc': train_acc, 'train_loss': train_loss,
         'val_acc': val_acc, 'val_loss': val_loss}

        wandb.log({'train_acc': train_acc, 'train_loss': train_loss,
         'val_acc': val_acc, 'val_loss': val_loss})
    modelname = 'best_model_epoch_'+str(best_epoch)
    wandb.log({'epoch_log': epoch_log, modelname: best_model})


def print_n_first_inputs(test_dataloader, device, model, classes, n):
    dataiter = iter(test_dataloader)
    images, labels = next(dataiter)
    images = images.to(device)

    print('GroundTruth: ', ' '.join(f'{classes[labels[j]]:5s}' for j in range(n)))
    outputs = model(images)

    _, predicted = torch.max(outputs, 1)

    print('Predicted: ', ' '.join(f'{classes[predicted[j]]:5s}'
                                  for j in range(n)))


def test(test_dataloader, device, model, classes, operation):
    correct_pred = {classname: 0 for classname in classes}
    total_pred = {classname: 0 for classname in classes}

    correct = 0
    total = 0
    model.eval()
    true_label = []
    pred_label = []
    with torch.no_grad():
        for data in test_dataloader:
            inputs, labels = data[0].to(device), data[1].to(device)
            outputs = model(inputs)
            true_label.extend(labels.cpu().numpy())
            _, predictions = torch.max(outputs, 1)
            pred_label.extend(predictions.cpu().numpy())
            total += labels.size(0)
            correct += (predictions == labels).sum().item()
            for label, prediction in zip(labels, predictions):
                if label == prediction:
                    correct_pred[classes[label]] += 1
                total_pred[classes[label]] += 1

    if operation == 'train':
        wandb.log({'Test Accuracy': correct / total})
    print(f'Accuracy of the network on the test images: {100 * correct / total: .3f} %')
    class_dict = {}
    for classname, correct_count in correct_pred.items():
        accuracy = 100 * float(correct_count) / total_pred[classname]
        print(f'Accuracy for class: {classname:5s} is {accuracy:.2f} %')
        class_dict[classname] = accuracy
    if operation == 'train':
        wandb.log({'class_acc': class_dict})

    cf_matrix = confusion_matrix(true_label, pred_label)
    plot_confusion_matrix(conf_mat=cf_matrix,
                          colorbar=True,
                          show_absolute=True,
                          show_normed=True,
                          class_names=list(classes),
                          hide_ticks=False)
    plt.show()


def get_image_size(dataloader):
    image_height = -1
    image_width = -1
    image_channels = -1
    for inputs, _ in dataloader:
        # [N,C,H,W]
        batch_size =  inputs.shape
        image_height = batch_size[2]
        image_width = batch_size[3]
        image_channels = batch_size[1]
        break
    return image_height, image_width, image_channels

def extract_attention_vit(device: str, data: torch.Tensor, model: ViT) -> list[torch.Tensor]:
    images = data
    images = images.to(device)
    patches = model.patch.forward(images)
    trans = model.trans
    weights_for_layers = list()
    for layer in trans:
        _, weights = layer.msa.multihead_attn(
                patches, patches, patches, need_weights=True, average_attn_weights = False)
        weights_for_layers.append(weights)
    return weights_for_layers


def extract_attention_logreg(device:str, data: torch.Tensor, model: nn.Sequential) -> list[torch.Tensor]:
    images, _ = data
    images = images.to(device)
    patches = model[0](images)
    _, weights = model[1].multihead_attn(
                patches, patches, patches, need_weights=True, average_attn_weights = False)
    return [weights]

def get_attention(device:str, data: torch.Tensor, model: ViT | nn.Sequential) -> list[torch.Tensor]:
    if type(model) == ViT:
        return extract_attention_vit(device, data, model)
    elif type(model) == nn.Sequential:
        return extract_attention_logreg(device, data, model)
    raise ValueError("Must support getting attention from model")


def find_image(model, path, composed_transforms, device):
        model.load_state_dict(torch.load(path))
        image_path = torch.load('test_image.pth')
        image_label = torch.load('test_label.pth')
        best_image_file = ''
        best_image_prob = 0
        best_image_file = ''
        worst_image_file = ''
        worst_image_prob = 0
        best_pred = []
        worst_pred = []
        for i in range(len(image_path)):
            img = Image.open(image_path[i])
            input_tensor = composed_transforms(img).unsqueeze(0).to(device)
            with torch.no_grad():
                out = model(input_tensor)[0]
                # prob = torch.nn.functional.softmax(out, dim=0)
                pred_prob, pred_label = torch.max(out, 0)
                if image_label[i] == 3:
                    if pred_label.item() == image_label[i]:
                        if pred_prob.item() > best_image_prob:
                            best_image_prob = pred_prob.item()
                            best_image_file = image_path[i]
                            best_pred = out
                if image_label[i] == 4:
                    if pred_label.item() != image_label[i]:
                        prob_diff = np.abs(pred_prob.item()-out[image_label[i]].item())
                        if prob_diff > worst_image_prob:
                            worst_image_file = image_path[i]
                            worst_image_prob = prob_diff
                            worst_pred = out
        print('The worst image:', worst_image_file, worst_pred)
        print('The best image', best_image_file, best_pred)


def plot_image(att_weights, image, image_size, patch_size, query_id):
        print(att_weights.shape)
        image_height, image_width, image_channels = image_size
        patch_height, patch_width = patch_size
        grid_size = (int(image_height / patch_height), int(image_width / patch_width))
        # Plot heatmap
        fig1 = plt.figure(figsize=(12, 8))
        fig1.canvas.manager.set_window_title('Attention maps across heads')
        for i in range(att_weights.shape[0]):
            attn_heatmap = att_weights[i, query_id, 1:].reshape(grid_size).detach().cpu().numpy()
            ax = fig1.add_subplot(3, 4, i + 1)
            ax.set_title(f"Head: {i}")
            ax.imshow(attn_heatmap)
            ax.axis('off')

        attn_maps = att_weights.to('cpu').detach().numpy()
        # Plot original image
        # TODO: Grid size is apparently an int *not tuple*. We need to find if
        # changing type will be a problem
        highlight_img = highlight_grid(image, [query_id], grid_size)
        fig2 = plt.figure(figsize=(3, 3))
        fig2.canvas.manager.set_window_title('The original image with query grid')
        plt.imshow(highlight_img)
        plt.axis('off')

        #  overlay attention maps with the input image
        fig3 = plt.figure(figsize=(12, 8))
        fig3.canvas.manager.set_window_title('Attention maps overlay with the input image')
        for i in range(att_weights.shape[0]):
            ax2 = fig3.add_subplot(3, 4, i + 1)
            mask = attn_maps[i,1:, 1:][query_id].reshape(grid_size)
            mask = Image.fromarray(mask).resize((image.size))
            ax2.imshow(highlight_img)
            #  TODO: numpy is not happy about this
            ax2.imshow(mask/np.max(mask), alpha=0.5, cmap='jet')
            ax2.set_title(f"Head: {i}")
            ax2.axis('off')
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Run a visual transformer in python')
    parser.add_argument('--patch-height', type=int, default=16, help='Patch height in pixels')
    parser.add_argument('--patch-width', type=int, default=16, help='Patch width in pixels')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size used')
    parser.add_argument('--dimensions', type=int, default=768, help='Number of dimensions to use')
    parser.add_argument('--path', type=str, default='./cifar_net.pth', help='Save location of net')
    parser.add_argument('--depth', type=int, default=12, help='Number of transformer blocks to use')
    parser.add_argument('--epochs', type=int, default=12, help='Number of epochs to run')
    parser.add_argument('--heads', type=int, default=12, help='number of heads for transformer')
    parser.add_argument('--process', type=str, default='train', help='Running process')
    parser.add_argument('--eval', action=argparse.BooleanOptionalAction, help='Use logistic regression')
    parser.add_argument('--emb-drop', type=float, default=0.0, help='Dropout in embedding')
    parser.add_argument('--logreg', action=argparse.BooleanOptionalAction, help='Use logistic regression')
    parser.add_argument('--dataset', type=str, default='cifar10', help='Specify data set to use')
    parser.add_argument('--continue-training', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--force-cpu', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--project', type=str, default='proj_cifar10', help='Specify project name to wandb')
    parser.add_argument('--img', type=str, default='./40410814_fba3837226_n.jpg', help='Give a image file')
    parser.add_argument('--query-id', type=int, default=48, help='query index for attention maps')

    args = parser.parse_args()
    train_dataloader, test_dataloader, val_dataloader, classes = get_data_set(args.dataset, args.batch_size)
    image_height, image_width, image_channels = get_image_size(test_dataloader)
    n_classes = len(classes)

    args = parser.parse_args()

    # Get cpu, gpu or mps device for training.
    device = (
        'cuda'
        if torch.cuda.is_available()
        else 'mps'
        if torch.backends.mps.is_available()
        else 'cpu'
    )
    if args.force_cpu == True:
        device='cpu'
    print(f'Using {device} device')
    if args.process == 'analyze' or args.process == 'eval':
        image = Image.open(args.img)
        composed_transforms, classes = get_classes_transforms(args.dataset)
        input_tensor = composed_transforms(image).unsqueeze(0).to(device)
        image_height = input_tensor.shape[2]
        image_width = input_tensor.shape[3]
        image_channels = input_tensor.shape[1]

    else:
        train_dataloader, test_dataloader, val_dataloader, classes = get_data_set(args.dataset, args.batch_size)
        image_height, image_width, image_channels = get_image_size(test_dataloader)

    n_classes = len(classes)
    image_size = (image_height, image_width, image_channels)
    patch_size = (args.patch_height, args.patch_width)

    if args.logreg:
        model = get_logreg_model(image_size,
                       patch_size,
                       args.dimensions,
                       args.depth,
                       emb_drop=0.0,
                       heads=args.heads,
                       num_classes=n_classes)
    else:
        model = ViT(image_size,
                  patch_size,
                  args.dimensions,
                  args.depth,
                  heads = args.heads)

    if args.continue_training:
        model.load_state_dict(torch.load(args.path))

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    if args.process == 'eval':
        model.load_state_dict(torch.load(args.path))
        test(test_dataloader, device, model, classes, operation=args.process)
    elif args.process == 'find_image':
        composed_transforms, classes = get_classes_transforms(args.dataset)
        find_image(model, args.path, composed_transforms, device)

    elif args.process == 'analyze':
        model.load_state_dict(torch.load(args.path))
        with torch.no_grad():
            # TODO: We have a possibly unbound error here. It should not exist
            # I need to refactor to fix it so I am leaving it for now.
            prob = model(input_tensor)[0]
            for i in range(len(prob)):
                print(f'The probability for {classes[i]}: {prob[i] * 100:.6f}%')

        # TODO: We have a possibly unbound error here. It should not exist
        # I need to refactor to fix it so I am leaving it for now.
        att_weights = get_attention(device, input_tensor, model)[0].squeeze()
        # TODO: We have a possibly unbound error here. It should not exist
        # I need to refactor to fix it so I am leaving it for now.
        plot_image(att_weights, image, (image_height, image_width, image_channels), (args.patch_height, args.patch_width), args.query_id)
    else:
        train(train_dataloader,
              val_dataloader,
              device,
              optimizer,
              model,
              criterion,
              args.epochs,
              args.batch_size,
              args.path,
              args.project)
        print('Finished Training')
        model.load_state_dict(torch.load(args.path))

    test(test_dataloader, device, model, classes, operation='eval')
    some_data = next(iter(test_dataloader))
    print(type(some_data))
    # best
    # image = Image.open(r'./data/flower_photos/daisy/169371301_d9b91a2a42.jpg')

    # worst
    image = Image.open(r'./data/flower_photos/tulips/132538272_63658146d9_n.jpg')
    mean = [0.46545458, 0.4257078, 0.3047903]
    std = [0.297482, 0.26868078, 0.29245248]
    seed = 1
    random.seed(seed)
    torch.manual_seed(seed)
    tfs = transforms.Compose([transforms.RandomResizedCrop(224),
                                     transforms.ToTensor(),
                                     transforms.Normalize(mean, std)])
    tensorimage = tfs(image)
    single = [rearrange(tensorimage, 'H W C -> 1 H W C') , torch.Tensor(1)]

    # TODO: fix type
    att_weights = get_attention(device, single, model)
    mat = att_weights[0][0][0]
    for l in att_weights[0][0]:
        plt.matshow(l.cpu().detach().numpy())
        plt.show()
    # plt.imshow(mat.cpu().detach())
    print(mat.cpu())
    print(torch.max(mat.cpu()))
    print(torch.min(mat.cpu()))
    # TODO: set return type of create_cluster
    embeddings = create_cluster(mat.cpu(),'sdp', 3, f'./images/{0}/cluster_{0}.png')
    labels = some_data[1]
    pred = model(some_data[0].to(device))
    # scores = list()
    # for i in range(1,10):
    #     kmeans = KMeans(init='k-means++', n_clusters=i)
    #     clusters = kmeans.fit(embeddings)
    #     scores.append(clusters.inertia_)

    # plt.plot(range(1,10), scores)
    # plt.title("Best image clustering result")
    # plt.show()
    m = len(embeddings[0])
    if m == 2:
        fig = plt.figure()
        ax = fig.add_subplot()
        ax.scatter([x[0] for x in embeddings], [x[1] for x in embeddings])
        ax.set_xlabel('0th dim')
        ax.set_ylabel('1st dim')
        plt.show()
    else:
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        ax.scatter([x[0] for x in embeddings], [x[1] for x in embeddings], [x[2] for x in embeddings])
        ax.set_xlabel('0th dim')
        ax.set_ylabel('1st dim')
        ax.set_zlabel('2nd dim')
        plt.show()
    labels = some_data[1]
    pred = model(some_data[0].to(device))
    scores = list()
    for i in range(1,10):
        kmeans = KMeans(init='k-means++', n_clusters=i)
        clusters = kmeans.fit(embeddings)
        scores.append(clusters.inertia_)

    plt.plot(range(1,10), scores)
    plt.title("Worst image clustering result")
    plt.show()


    # for i in range(32):
    #     label = f'{torch.argmax(pred[i])}:{labels[i]}'
    #     visualize_patches(some_data[0],
    #                       (image_height, image_width, image_channels),
    #                       (args.patch_height, args.patch_width),
    #                       label,
    #                       image_index=i)

    # att_weights = get_attention(device, some_data, model)
    # for head_i in range(12):
    #     for image_i in range(32):
    #         mat = att_weights[0][image_i][head_i]
    #         plt.imshow(mat.detach().cpu().numpy())
    #         plt.savefig(f'./images/{image_i}/attention_{head_i}.png')
    #         plt.clf()

    #         create_cluster(mat.cpu(),'kmeans', 3, f'./images/{image_i}/cluster_{head_i}.png')
    # generate_videos(some_data[0], att_weights)
    # optimizer = optim.AdamW(model.parameters(), lr=0.0001)

if __name__ == '__main__':
    main()
