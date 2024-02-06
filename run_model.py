#!/usr/bin/env python3
import sys

import argparse
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
from einops import repeat
from einops.layers.torch import Rearrange
from tqdm import tqdm

class BColors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


class PatchEmbeddingLayer(nn.Module):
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
    def __init__(self,
                 dimensions,
                 num_heads = 12,
                 attn_dropout = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dimensions)
        self.mutlihead_attn = nn.MultiheadAttention(num_heads= num_heads,
                                               embed_dim=dimensions,
                                               dropout=attn_dropout,
                                               batch_first=True)

    def forward(self, x):
        x = self.norm(x)
        attn_output, _ = self.mutlihead_attn(x,x,x, need_weights=False)
        return attn_output


class Perceptron(nn.Module):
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
        if depth == 0:
            self.trans = Perceptron(
                    embedding_dims=dimensions,
                    size=hidden_size,
                    dropout=perceptron_drop)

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
          batch_size):
    val_score = 0
    num_val_batches = len(val_dataloader)
    for epoch in range(num_epochs):
        running_loss = 0.0
        running_accurate = 0
        data_loader = tqdm(train_dataloader, file=sys.stdout)
        for i, data in enumerate(data_loader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)


            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_accurate += torch.eq(torch.max(outputs, 1)[1], labels).sum()

            running_loss += loss.item()
            data_loader.desc = f'[train epoch {epoch}/{num_epochs}] '\
                + f'loss: {running_loss/(i+1):.3f}, '\
                + f'acc: {running_accurate/(batch_size*(i+1)):.3f}, '\
                + f'val: {val_score/(batch_size*num_val_batches):.3f}'

        # Calculate validation score
        running_verification = 0
        for data in iter(val_dataloader):
            inputs, labels = data[0].to(device), data[1].to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_verification += torch.eq(torch.max(outputs, 1)[1], labels).sum()
        val_score = running_verification

def visualize_some_inputs(test_dataloader, device, model, classes):
    dataiter = iter(test_dataloader)
    images, labels = next(dataiter)
    images = images.to(device)

    print('GroundTruth: ', ' '.join(f'{classes[labels[j]]:5s}' for j in range(4)))
    outputs = model(images)

    _, predicted = torch.max(outputs, 1)

    print('Predicted: ', ' '.join(f'{classes[predicted[j]]:5s}'
                                  for j in range(4)))

def test(test_dataloader, device, model, classes):
    correct_pred = {classname: 0 for classname in classes}
    total_pred = {classname: 0 for classname in classes}

    correct = 0
    total = 0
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

    print(f'Accuracy of the network on the test images: {100 * correct // total} %')
    for classname, correct_count in correct_pred.items():
        accuracy = 100 * float(correct_count) / total_pred[classname]
        print(f'Accuracy for class: {classname:5s} is {accuracy:.1f} %')


def get_data(batch_size):
    # Download training data from open datasets.
    training_data = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=ToTensor(),
    )

    # Download test data from open datasets.
    test_data = datasets.CIFAR10(
        root="data",
        train=False,
        download=True,
        transform=ToTensor(),
    )
    test_set, val_set = torch.utils.data.random_split(test_data, [0.5, 0.5])


    # Create data loaders.
    train_dataloader = DataLoader(training_data, batch_size=batch_size)
    test_dataloader = DataLoader(test_set, batch_size=batch_size)
    val_dataloader = DataLoader(val_set, batch_size=batch_size)

    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse',
           'ship', 'truck')
    return train_dataloader, test_dataloader, val_dataloader, classes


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
    args = parser.parse_args()

    train_dataloader, test_dataloader, val_dataloader, classes = get_data(args.batch_size)
    image_height = -1
    image_width = -1
    image_channels = -1
    for inputs, _ in test_dataloader:
        # [N,C,H,W]
        batch_size =  inputs.shape
        image_height = batch_size[2]
        image_width = batch_size[3]
        image_channels = batch_size[1]
        break
    # Get cpu, gpu or mps device for training.
    device = (
        'cuda'
        if torch.cuda.is_available()
        else 'mps'
        if torch.backends.mps.is_available()
        else 'cpu'
    )
    print(f'Using {device} device')

    vit = ViT((image_height, image_width, image_channels),
              (args.patch_height, args.patch_width),
              args.dimensions,
              args.depth,
              heads = args.heads)
    vit.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(vit.parameters(), lr=0.001, momentum=0.9)
    train(train_dataloader,
          val_dataloader,
          device,
          optimizer,
          vit,
          criterion,
          args.epochs,
          args.batch_size)
    print('Finished Training')
    torch.save(vit.state_dict(), args.path)
    test(test_dataloader, device, vit, classes)

if __name__ == '__main__':
    main()
