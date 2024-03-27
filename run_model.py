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
from terminal_colors import BColors
import wget
import gzip
import os
import tarfile
from torchvision.datasets import ImageFolder
from torchvision import transforms
from view_model import generate_animation, generate_videos, visualize_patches
from create_cluster import create_cluster
import matplotlib.pyplot as plt
import numpy as np
import random
from my_dataset import MyDataSet
import wandb
from PIL import Image
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt


class LogisticRegression(torch.nn.Module):
    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.flatten = Rearrange('N C D -> N (C D)')
        self.linear = torch.nn.Linear(n_inputs, n_outputs)
        self.n_outputs = n_outputs

    def forward(self, x):
        x = self.flatten(x)
        x = nn.functional.softmax(self.linear(x), 1)
        # x = torch.sigmoid(self.linear(x))
        return x # nn.functional.one_hot(x, num_classes=self.n_outputs)


class PatchEmbeddingLayer(nn.Module):
    '''
    Image to patch embedding
    Args:
        image_size: The size of images
        patch_size: The size of patches
        dimensions: The embedding dimensions
        dropout: Dropout rate
    '''
    def __init__(self, image_size, patch_size, dimensions, dropout):
        super().__init__()
        image_height, image_width, image_channels = image_size
        patch_height, patch_width = patch_size
        assert image_width/patch_width,\
                f'{BColors.FAIL} Image width {image_width} must be divisible by '\
                + f'patch width {patch_width}. {BColors.ENDC}'
        assert image_height/patch_height,\
                f'{BColors.FAIL} Image height {image_height} must be divisible by '\
                + f'patch height {patch_height}. {BColors.ENDC}'

        num_patches = (image_height//patch_height) * (image_width // patch_width)

        embedding_dims = image_channels * patch_height*patch_width
        self.patch_embeddings = nn.Sequential(
                Rearrange('N C (H P1) (W P2) -> N (H W) (P1 P2 C)',
                          P1= patch_height, P2=patch_width),
                nn.LayerNorm(embedding_dims),
                nn.Linear(embedding_dims, dimensions),
                nn.LayerNorm(dimensions)
                )
        self.position = nn.Parameter(
                torch.rand(1, num_patches + 1, dimensions))
        self.class_token = nn.Parameter(
                torch.rand(1, 1, dimensions))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.patch_embeddings(x)
        num_in_batch, num_values, _ = x.shape
        class_tokens = repeat(self.class_token, '1 1 d -> b 1 d', b=num_in_batch)
        x = torch.cat((class_tokens, x), dim = 1)
        x += self.position[:, :(num_values+1)]
        x = self.dropout(x)
        return x


class MultiHeadSelfAttentionBlock(nn.Module):
    '''
    Args:
        dimensions: The embedding dimensions
        num_heads: Number of attention heads. Default value = 12
        attn_dropout: Dropout rate. Default value = 0.0
    '''
    def __init__(self,
                 dimensions,
                 num_heads = 12,
                 attn_dropout = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dimensions)
        self.multihead_attn = nn.MultiheadAttention(num_heads= num_heads,
                                               embed_dim=dimensions,
                                               dropout=attn_dropout,
                                               batch_first=True)

    def forward(self, x):
        x = self.norm(x)
        attn_output, _ = self.multihead_attn(x,x,x, need_weights=False)
        return attn_output


class Perceptron(nn.Module):
    '''
    MLP
    Args:
        embedding_dims: The embedding dimensions
        size: The hidden size
        dropout: Dropout rate
    '''
    def __init__(self, embedding_dims, size, dropout):
        super().__init__()
        self.net = nn.Sequential(
                nn.LayerNorm(embedding_dims),
                nn.Linear(embedding_dims, size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(size, embedding_dims),
                nn.Dropout(dropout)
                )
    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    '''
    Transformer block
    Args:
        dimensions: The embedding dimensions
        perceptron_drop: The dropout rate for the mlp
        attn_drop = The dropout rate for the attention layer
        hidden_size: The hidden size
        heads: Number of attention heads.
    '''
    def __init__(self,
                 dimensions = 768,
                 perceptron_drop = 0.1,
                 attn_drop = 0.0,
                 hidden_size = 3072,
                 heads = 12):
        super().__init__()

        self.msa = MultiHeadSelfAttentionBlock(
                dimensions=dimensions,
                num_heads=heads,
                attn_dropout=attn_drop)
        self.mlp = Perceptron(
                embedding_dims=dimensions,
                size=hidden_size,
                dropout=perceptron_drop)

    def forward(self, x):
        x = self.msa(x) + x
        x = self.mlp(x) + x
        return x


class ViT(nn.Module):
    '''
    Vision Transformer
    Args:
        image_size: The size of images
        patch_size: The size of patches
        dimensions: The embedding dimensions
        depth: The number of encoders
        perceptron_drop: The dropout rate for mlp
        attn_drop: The dropout rate for attention layer
        emb_drop: The dropout rate for embedding
        hidden_size: Hidden size
        heads: The number of heads
        num_classes: The number of classes for the input images
    '''
    def __init__(self,
                 image_size,
                 patch_size,
                 dimensions,
                 depth,
                 perceptron_drop = 0.1,
                 attn_drop = 0.0,
                 emb_drop = 0.0,
                 hidden_size = 3072,
                 heads = 12,
                 num_classes = 10):
        super().__init__()

        self.patch = PatchEmbeddingLayer(image_size, patch_size, dimensions, emb_drop)

        repeated_layer = [TransformerBlock(
            dimensions = dimensions,
            perceptron_drop=perceptron_drop,
            attn_drop=attn_drop,
            hidden_size=hidden_size,
            heads=heads)
                          for _ in range(depth)]
        self.trans = nn.Sequential(*repeated_layer)
        # We need to do something when we have 0 layers of transformers.
        if depth == 0:
            self.trans = nn.Sequential(Perceptron(
                    embedding_dims=dimensions,
                    size=hidden_size,
                    dropout=perceptron_drop))

        self.classifier = nn.Sequential(
                  nn.LayerNorm(dimensions),
                  nn.Linear(in_features=dimensions,
                            out_features=num_classes))

    def forward(self, x):
        x = self.patch(x)
        x = self.trans(x)[:,0]
        x = self.classifier(x)
        return x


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
    return true_label, pred_label


def get_transforms(data_set):
    if data_set == 'cifar10':
        cifar_tfs = v2.Compose([AutoAugment(policy=AutoAugmentPolicy.CIFAR10), ToTensor()])
        return {'train': cifar_tfs, 'val': cifar_tfs, 'test': cifar_tfs}
    elif data_set == 'cinic_10':
        cinic_mean = [0.47889522, 0.47227842, 0.43047404]
        cinic_std = [0.24205776, 0.23828046, 0.25874835]
        cinic_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(cinic_mean, cinic_std),
        ])
        return {'train': cinic_tf, 'val': cinic_tf, 'test': cinic_tf}
    elif data_set == 'flower':
        mean = [0.46545458, 0.4257078, 0.3047903]
        std = [0.297482, 0.26868078, 0.29245248]
        flower_train_tfs = transforms.Compose([transforms.RandomResizedCrop(224),
                                         transforms.RandomHorizontalFlip(),
                                         transforms.ToTensor(),
                                         transforms.Normalize(mean, std)])
        flower_validate_tfs= transforms.Compose([transforms.Resize(256),
                                       transforms.CenterCrop(224),
                                       transforms.ToTensor(),
                                       transforms.Normalize(mean, std)])
        data_transform = {
            "train": flower_train_tfs,
            "val": flower_validate_tfs,
            "test": flower_validate_tfs}
        return data_transform
    elif data_set == 'fashionmnist':
        mean = [0.1307]
        std = [0.3081]
        tfs = v2.Compose([
        ToTensor(),
        v2.Normalize(mean, std)
        ])
        return {'train': tfs, 'val': tfs, 'test': tfs}
    else:
        return {}  # TODO: Crash here instead


def get_classes(data_set):
    if data_set == 'cifar10':
        classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse',
               'ship', 'truck')
        return classes
    elif data_set == 'cinic10':
        classes = ('airplane', 'automobile', 'bird', 'cat',
                   'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
        return classes
    elif data_set == 'flower':
        classes = ('daisy', 'dandelion', 'roses', 'sunflowers', 'tulips')
        return classes
    elif data_set == 'fashionmnist':
        return datasets.FashionMNIST.classes
    else:
        return [] # TODO: Crash here


def get_classes_transforms(data_set):
    comp_trans = get_transforms(data_set)
    classes = get_classes(data_set)
    return comp_trans['train'], classes


def get_cifar10_data(batch_size):
    generator = torch.Generator()
    generator.manual_seed(0)
    composed_transforms = get_transforms('cifar10')
    composed_transforms = composed_transforms['train']
    classes = get_classes('cifar10')
    training_data = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=composed_transforms,
    )
    test_data = datasets.CIFAR10(
        root="data",
        train=False,
        download=True,
        transform=ToTensor(),
    )
    test_set, val_set = torch.utils.data.random_split(test_data, [0.5, 0.5], generator=generator)

    # Create data loaders.
    train_dataloader = DataLoader(training_data, batch_size=batch_size)
    test_dataloader = DataLoader(test_set, batch_size=batch_size)
    val_dataloader = DataLoader(val_set, batch_size=batch_size)

    return train_dataloader, test_dataloader, val_dataloader, classes


def un_gz(file_name):
    '''ungz zip file'''
    f_name = file_name.replace(".gz", "")
    g_file = gzip.GzipFile(file_name)
    open(f_name, "wb+").write(g_file.read())
    g_file.close()


def un_tar(file_name):
    '''untar zip file'''
    root = 'data'
    tar = tarfile.open(file_name)
    names = tar.getnames()
    if os.path.isdir(root):
        pass
    else:
        os.mkdir(root)
    for name in names:
        tar.extract(name, root)
    tar.close()


def get_cinic10_data(batch_size):
    if not os.path.isfile('CINIC-10.tar'):
        print('Downloading Cinic10 dataset')
        url = "https://datashare.is.ed.ac.uk/bitstream/handle/10283/3192/CINIC-10.tar.gz"
        path = ''
        wget.download(url, path)
        un_gz("CINIC-10.tar.gz")
        print('Unziping the dataset')
        un_tar("CINIC-10.tar")
        print('Unzip completed')
    else:
        if not os.path.exists('./data'):
            un_tar("CINIC-10.tar")
    print('File is already downloaded and unziped')
    train_folder = './data/train'
    test_folder = './data/test'
    val_folder = './data/valid'
    composed_transforms = get_transforms('cinic10')
    composed_transforms = composed_transforms['train']
    classes = get_classes('cinic10')

    train_data = ImageFolder(root=train_folder, transform=composed_transforms)
    test_data = ImageFolder(root=test_folder, transform=composed_transforms)
    val_data = ImageFolder(root=val_folder, transform=composed_transforms)

    # Create dataloaders for the Train and Test datasets
    train_dataloader = DataLoader(train_data, shuffle= True, batch_size=batch_size)
    test_dataloader = DataLoader(test_data, shuffle= False, batch_size=batch_size)
    val_dataloader = DataLoader(val_data, shuffle = False, batch_size=batch_size)

    return train_dataloader, test_dataloader, val_dataloader, classes

def get_flower_data(batch_size):
    data_transform = get_transforms('flower')
    classes = get_classes('flower')
    data_path = './data/flower_photos'
    if not os.path.isfile('./data/flower_photos.tgz'):
        print('Downloading Flower dataset')
        url = 'https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz'
        path = './data'
        wget.download(url, path)
        file_path = os.path.join(path, "flower_photos.tgz")
        un_tar(file_path)
        print('Unzip completed')
    else:
        if not os.path.exists(data_path):
            un_tar("flower_photos.tgz")
    print('File is already downloaded and unziped')
    if not (os.path.isfile('flower_train_dataloader.pth') and os.path.isfile('flower_test_dataloader.pth') and
            os.path.isfile('flower_val_dataloader.pth')):

        train_images_path, train_images_label, val_images_path, val_images_label, test_images_path, \
            test_images_label = read_split_data(
            data_path)
        torch.save(test_images_path, 'test_image.pth')
        torch.save(test_images_label, 'test_label.pth')

        # Training set
        train_dataset = MyDataSet(images_path=train_images_path,
                                  images_class=train_images_label,
                                  transform=data_transform["train"])

        # Validation set
        val_dataset = MyDataSet(images_path=val_images_path,
                                images_class=val_images_label,
                                transform=data_transform["val"])

        # Test set
        test_dataset = MyDataSet(images_path=test_images_path,
                                 images_class=test_images_label,
                                 transform=data_transform["test"])
        nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
        print('Using {} dataloader workers every process'.format(nw))
        train_dataloader = torch.utils.data.DataLoader(train_dataset,
                                                       batch_size=batch_size,
                                                       shuffle=True,
                                                       pin_memory=True,
                                                       num_workers=nw,
                                                       collate_fn=train_dataset.collate_fn)

        val_dataloader = torch.utils.data.DataLoader(val_dataset,
                                                     batch_size=batch_size,
                                                     shuffle=False,
                                                     pin_memory=True,
                                                     num_workers=nw,
                                                     collate_fn=val_dataset.collate_fn)
        test_dataloader = torch.utils.data.DataLoader(test_dataset,
                                                      batch_size=batch_size,
                                                      shuffle=False,
                                                      pin_memory=True,
                                                      num_workers=nw,
                                                      collate_fn=val_dataset.collate_fn)
        torch.save(train_dataloader, 'flower_train_dataloader.pth')
        torch.save(val_dataloader, 'flower_val_dataloader.pth')
        torch.save(test_dataloader, 'flower_test_dataloader.pth')
    else:
        train_dataloader = torch.load('flower_train_dataloader.pth')
        test_dataloader = torch.load('flower_test_dataloader.pth')
        val_dataloader = torch.load('flower_val_dataloader.pth')

    return train_dataloader, test_dataloader, val_dataloader, classes


def get_fashionmnist_data(batch_size):
    generator = torch.Generator()
    generator.manual_seed(0)
    composed_transforms = get_transforms('fashionmnist')
    composed_transforms = composed_transforms['train']

    classes = get_classes('fashionmnist')
    training_data = datasets.FashionMNIST(
        root="data",
        train=True,
        download=True,
        transform=composed_transforms,
    )
    test_data = datasets.FashionMNIST(
        root="data",
        train=False,
        download=True,
        transform=composed_transforms,
    )
    test_set, val_set = torch.utils.data.random_split(test_data, [0.5, 0.5], generator=generator)

    # Create data loaders.
    train_dataloader = DataLoader(training_data, batch_size=batch_size)
    test_dataloader = DataLoader(test_set, batch_size=batch_size)
    val_dataloader = DataLoader(val_set, batch_size=batch_size)

    return train_dataloader, test_dataloader, val_dataloader, classes


def get_data_set(dataset, batch_size):
    if dataset == 'fashionmnist':
        return get_fashionmnist_data(batch_size)
    elif dataset == 'cifar10':
        return get_cifar10_data(batch_size)
    elif dataset == 'cinic10':
        return get_cinic10_data(batch_size)
    elif dataset == 'flower':
        return get_flower_data(batch_size)
    else:
        print(f'{BColors.WARNING} Data set {dataset} is not recognized. '\
                + f'Using cifar10 {BColors.ENDC}')
        return get_cifar10_data(batch_size)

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


def extract_attention_logreg(device:str, data: torch.Tensor, model: torch.nn.Sequential) -> list[torch.Tensor]:
    images, _ = data
    images = images.to(device)
    patches = model[0](images)
    _, weights = model[1].multihead_attn(
                patches, patches, patches, need_weights=True, average_attn_weights = False)
    return [weights]

def get_attention(device:str, data: torch.Tensor, model: ViT or torch.nn.Sequential) -> list[torch.Tensor]:
    if type(model) == ViT:
        return extract_attention_vit(device, data, model)
    elif type(model) == torch.nn.Sequential:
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

def tuple_type(strings):
    strings = strings.replace("(", "").replace(")", "")
    mapped_int = map(int, strings.split(","))
    return tuple(mapped_int)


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
    parser.add_argument('--label-pair', type = tuple_type, default = (1, 2), help='Label pairs for comparing clusterings')
    parser.add_argument('--project', type=str, default='proj_cifar10', help='Specify project name to wandb')
    parser.add_argument('--img', type=str, default='./40410814_fba3837226_n.jpg', help='Give a image file')
    parser.add_argument('--query-id', type=int, default=48, help='query index for attention maps')

    args = parser.parse_args()
    if args.process == 'eval' or args.process == 'train':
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

    if args.logreg:
        num_patches = (image_height//args.patch_height) * (image_width // args.patch_width)
        patch = PatchEmbeddingLayer((image_height, image_width, image_channels), (args.patch_height, args.patch_width), args.dimensions, args.emb_drop)
        log_reg = LogisticRegression((num_patches+1)*args.dimensions, n_classes)
        if args.depth == 0:
            model = nn.Sequential(patch, log_reg)
        else:
            assert args.depth == 1,\
                    f'{BColors.FAIL} Only one layer of attention supported for now. '\
                    + f'{BColors.ENDC}'
            model = nn.Sequential(patch,
                                  MultiHeadSelfAttentionBlock(args.dimensions, num_heads=args.heads),
                                  log_reg)
    else:
        model = ViT((image_height, image_width, image_channels),
                  (args.patch_height, args.patch_width),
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
        model.load_state_dict(torch.load(args.path))
        true, pred = test(test_dataloader, device, model, classes, operation=args.process)
        img_path = torch.load('test_image.pth')

        def get_label_pairs(label_pair, label_file):
            label_1, label_2 = label_pair
            model.load_state_dict(torch.load(args.path))
            correct_pred = []
            incorrect_pred = []
            for i in range(len(true)):
                if true[i] == label_1:
                    if pred[i] == label_1:
                        correct_pred.append(img_path[i])
                    if pred[i] == label_2:
                        incorrect_pred.append(img_path[i])
            return correct_pred, incorrect_pred
        correct_pred, incorrect_pred = get_label_pairs(args.label_pair, img_path)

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

    # test(test_dataloader, device, model, classes, operation='eval')
    # some_data = next(iter(test_dataloader))
    # best
    # image = Image.open(r'./data/flower_photos/daisy/169371301_d9b91a2a42.jpg')

    # plot figure

    # Need input_list and
    def plot_clusterings(incorrect_pred, correct_pred, device, model, heads):
        num_samples = len(incorrect_pred)
        correct_list = random.sample(correct_pred, num_samples)
        input_list = [correct_list, incorrect_pred]
        count = 0
        model = model
        for j in range(len(input_list)):
            target = input_list[j]
            for ind in range(num_samples):
                image = Image.open(target[ind])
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

                att_weights = get_attention(device, single, model)
                for h in range(heads):
                    mat = att_weights[0][0][h]
                    embeddings = create_cluster(mat.cpu(), 'sdp', 3, f'./images/{0}/cluster_{0}.png')
                    m = len(embeddings[0])
                    fig1 = plt.figure(figsize=(16, 12))
                    if m == 2:
                        ax = fig1.add_subplot()
                        ax.scatter([x[0] for x in embeddings], [x[1] for x in embeddings])
                        ax.set_xlabel('0th dim')
                        ax.set_ylabel('1st dim')
                        fig1.savefig(str(h)+'.png', bbox_inches='tight', pad_inches = -0.1)
                        plt.close()
                    elif m == 1:
                        ax = fig1.add_subplot()
                        ax.scatter([x[0] for x in embeddings], [0 for x in embeddings])
                        ax.set_xlabel('0th dim')
                        ax.set_ylabel('1st dim')
                        fig1.savefig(str(h) + '.png', bbox_inches='tight', pad_inches=-0.1)
                        plt.close()
                    else:
                        ax = fig1.add_subplot(projection='3d')
                        ax.scatter([x[0] for x in embeddings], [x[1] for x in embeddings], [x[2] for x in embeddings])
                        ax.set_xlabel('0th dim')
                        ax.set_ylabel('1st dim')
                        ax.set_zlabel('2nd dim')
                        fig1.savefig(str(h) + '.png', bbox_inches='tight', pad_inches = -0.1)
                        plt.close()
                fig2 = plt.figure(figsize=(12, 8))
                fig2.canvas.manager.set_window_title(target[ind])
                original = Image.open(target[ind])
                fig2.add_subplot(3, 2, 1)
                plt.imshow(original)
                plt.axis('off')
                plt.title('original image: '+ target[ind])
                for head in range(heads):
                    img = Image.open(str(head)+'.png')
                    fig2.add_subplot(3, 2, head+3)
                    plt.imshow(img)
                    plt.axis('off')
                    plt.title('head: '+ str(head))
                fig2.tight_layout()
                if count == 0:
                    fig2.savefig('Correct_'+str(ind)+'.pdf')
                else:
                    fig2.savefig('Incorrect_'+str(ind)+'.pdf')
                plt.close()
            count += 1

    plot_clusterings(incorrect_pred, correct_pred, device, model, args.heads)

if __name__ == '__main__':
    main()
