#!/usr/bin/env python3
import sys
import argparse
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor, v2, AutoAugment, AutoAugmentPolicy, ToPILImage
from einops import repeat, rearrange
from einops.layers.torch import Rearrange
from tqdm import tqdm
from terminal_colors import BColors
import wget
import shutil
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
from utils import read_split_data
from my_dataset import MyDataSet
import wandb
from PIL import Image
from sklearn.cluster import KMeans


class LogisticRegression(torch.nn.Module):
    def __init__(self, n_inputs, n_outputs):
        super().__init__()
        self.flatten = Rearrange('N C D -> N (C D)')
        self.linear = torch.nn.Linear(n_inputs, n_outputs)
        self.n_outputs = n_outputs

    def forward(self, x):
        x = self.flatten(x)
        x = torch.sigmoid(self.linear(x))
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
    best_model = {}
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

def test(test_dataloader, device, model, classes):
    correct_pred = {classname: 0 for classname in classes}
    total_pred = {classname: 0 for classname in classes}

    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for data in test_dataloader:
            inputs, labels = data[0].to(device), data[1].to(device)
            outputs = model(inputs)
            _, predictions = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()
            for label, prediction in zip(labels, predictions):
                if label == prediction:
                    correct_pred[classes[label]] += 1
                total_pred[classes[label]] += 1
    wandb.log({'Test Accuracy': correct / total})
    print(f'Accuracy of the network on the test images: {100 * correct // total} %')
    class_dict = {}
    for classname, correct_count in correct_pred.items():
        accuracy = 100 * float(correct_count) / total_pred[classname]
        print(f'Accuracy for class: {classname:5s} is {accuracy:.1f} %')
        class_dict[classname] = accuracy
    wandb.log({'class_acc': class_dict})

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_cifar10_data(batch_size):
    generator = torch.Generator()
    generator.manual_seed(0)
    transforms = v2.Compose([AutoAugment(policy=AutoAugmentPolicy.CIFAR10), ToTensor()])
    training_data = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=transforms,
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

    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse',
           'ship', 'truck')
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
    cinic_mean = [0.47889522, 0.47227842, 0.43047404]
    cinic_std = [0.24205776, 0.23828046, 0.25874835]

    transform_train = transforms.Compose([
        #transforms.RandomCrop(32, padding=1),
        #transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(cinic_mean, cinic_std),
    ])
    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cinic_mean, cinic_std),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cinic_mean, cinic_std),
    ])

    train_data = ImageFolder(root=train_folder, transform=transform_train)
    test_data = ImageFolder(root=test_folder, transform=transform_test)
    val_data = ImageFolder(root=val_folder, transform=transform_val)


    # Create dataloaders for the Train and Test datasets
    train_dataloader = DataLoader(train_data, shuffle= True, batch_size=batch_size)
    test_dataloader = DataLoader(test_data, shuffle= False, batch_size=batch_size)
    val_dataloader = DataLoader(val_data, shuffle = False, batch_size=batch_size)
    classes = ('airplane', 'automobile', 'bird', 'cat',
               'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
    return train_dataloader, test_dataloader, val_dataloader, classes

def get_flower_data(batch_size):
    data_path = './data/flower_photos'
    if not os.path.isfile('./data/flower_photos.tgz'):
        print('Downloading Flower dataset')
        url = 'https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz'
        path = './data'
        wget.download(url, path)
        # un_gz("flower_data.tar.gz")
        # print('Unziping the dataset')
        file_path = os.path.join(path, "flower_photos.tgz")
        un_tar(file_path)
        print('Unzip completed')
    else:
        if not os.path.exists(data_path):
            un_tar("flower_photos.tgz")
    print('File is already downloaded and unziped')

    mean = [0.46545458, 0.4257078, 0.3047903]
    std = [0.297482, 0.26868078, 0.29245248]

    train_images_path, train_images_label, val_images_path, val_images_label, test_images_path, test_images_label = read_split_data(
        data_path)

    data_transform = {
        "train": transforms.Compose([transforms.RandomResizedCrop(224),
                                     transforms.RandomHorizontalFlip(),
                                     transforms.ToTensor(),
                                     transforms.Normalize(mean, std)]),
        "val": transforms.Compose([transforms.Resize(256),
                                   transforms.CenterCrop(224),
                                   transforms.ToTensor(),
                                   transforms.Normalize(mean, std)]),
        "test": transforms.Compose([transforms.Resize(256),
                                    transforms.CenterCrop(224),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean, std)])}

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
                                                 shuffle=True,
                                                 pin_memory=True,
                                                 num_workers=nw,
                                                 collate_fn=val_dataset.collate_fn)
    test_dataloader = torch.utils.data.DataLoader(test_dataset,
                                                  batch_size=batch_size,
                                                  shuffle=True,
                                                  pin_memory=True,
                                                  num_workers=nw,
                                                  collate_fn=val_dataset.collate_fn)
    classes = ('daisy', 'dandelion', 'roses', 'sunflowers', 'tulips')
    return train_dataloader, test_dataloader, val_dataloader, classes


def get_fashionmnist_data(batch_size):
    generator = torch.Generator()
    generator.manual_seed(0)
    transforms = v2.Compose([
    #v2.RandomResizedCrop(size=(28, 28), antialias=True),
    #v2.RandomHorizontalFlip(p=0.5),
    ToTensor(),
    v2.Normalize((0.1307,), (0.3081,))
    ])
    test_transforms = v2.Compose([
        ToTensor(),
        v2.Normalize((0.1307,), (0.3081,))])

    training_data = datasets.FashionMNIST(
        root="data",
        train=True,
        download=True,
        transform=transforms,
    )
    test_data = datasets.FashionMNIST(
        root="data",
        train=False,
        download=True,
        transform=test_transforms,
    )
    test_set, val_set = torch.utils.data.random_split(test_data, [0.5, 0.5], generator=generator)


    g = torch.Generator()
    g.manual_seed(0)
    # Create data loaders.
    train_dataloader = DataLoader(training_data, batch_size=batch_size)
    test_dataloader = DataLoader(test_set, batch_size=batch_size,
                                     worker_init_fn=seed_worker, generator=g,)
    val_dataloader = DataLoader(val_set, batch_size=batch_size)

    classes = datasets.FashionMNIST.classes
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
    images, _ = data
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


def get_attention(device:str, data: torch.Tensor, model: ViT|torch.nn.Sequential) -> list[torch.Tensor]:
    if type(model) == ViT:
        return extract_attention_vit(device, data, model)
    elif type(model) == torch.nn.Sequential:
        return extract_attention_logreg(device, data, model)
    raise ValueError("Must support getting attention from model")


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
    parser.add_argument('--eval', action=argparse.BooleanOptionalAction)
    parser.add_argument('--emb-drop', type=float, default=0.0, help='Dropout in embedding')
    parser.add_argument('--logreg', action=argparse.BooleanOptionalAction, help='Use logistic regression')
    parser.add_argument('--dataset', type=str, default='cifar10', help='Specify data set to use')
    parser.add_argument('--continue-training', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--force-cpu', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--project', type=str, default='proj_cifar10', help='Specify project name to wandb')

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
    if not args.eval:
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
        #torch.save(model.state_dict(), args.path)
    else:
        model.load_state_dict(torch.load(args.path))

    wandb.init()
    test(test_dataloader, device, model, classes)
    some_data = next(iter(test_dataloader))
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

    att_weights = get_attention(device, single, model)
    mat = att_weights[0][0][0]
    for l in att_weights[0][0]:
        plt.matshow(l.cpu().detach().numpy())
        plt.show()
    # plt.imshow(mat.cpu().detach())
    print(mat.cpu())
    print(torch.max(mat.cpu()))
    print(torch.min(mat.cpu()))
    embeddings = create_cluster(mat.cpu(),'sdp', 3, f'./images/{0}/cluster_{0}.png')
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.scatter([x[0] for x in embeddings], [x[1] for x in embeddings], [x[2] for x in embeddings])
    ax.set_xlabel('0th dim')
    ax.set_ylabel('1st dim')
    ax.set_zlabel('2nd dim')
    plt.show()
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
