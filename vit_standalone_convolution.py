#!/usr/bin/env python3

import torch
import torchvision
from torch import dropout, nn
from torch.nn.modules.dropout import Dropout
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt
import numpy as np 
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from tqdm import tqdm
import sys


## From pytorch tutorial
def imshow(img):
    img = img / 2 + 0.5     # unnormalize
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()

class bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

PATCH_SIZE = 16
BATCH_SIZE = 32 
IMAGE_WIDTH = 32
IMAGE_HEIGHT = IMAGE_WIDTH
IMAGE_CHANNELS = 3 
EMBEDDING_DIMS = IMAGE_CHANNELS * PATCH_SIZE**2
NUM_PATCHES = (IMAGE_WIDTH/PATCH_SIZE) * (IMAGE_HEIGHT/PATCH_SIZE)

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


# Create data loaders.
train_dataloader = DataLoader(training_data, batch_size=BATCH_SIZE, drop_last=True)
test_dataloader = DataLoader(test_data, batch_size=BATCH_SIZE, drop_last=True)

for X, y in test_dataloader:
    print(f"Shape of X [N, C, H, W]: {X.shape}")
    print(f"Shape of y: {y.shape} {y.dtype}")
    break

# Get cpu, gpu or mps device for training.
device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Using {device} device")


assert IMAGE_WIDTH/PATCH_SIZE, print(f'{bcolors.FAIL} Image width {IMAGE_WIDTH} must be divisible by patch size {PATCH_SIZE}. {bcolors.ENDC}')
assert IMAGE_HEIGHT/PATCH_SIZE, print(f'{bcolors.FAIL} Image height {IMAGE_HEIGHT} must be divisible by patch size {PATCH_SIZE}. {bcolors.ENDC}')

def test():
    conv = nn.Conv2d(in_channels = IMAGE_CHANNELS,
                     out_channels=EMBEDDING_DIMS,
                     kernel_size=PATCH_SIZE,
                     stride=PATCH_SIZE)


    random_images, random_labels = next(iter(test_dataloader))
    convoluted_random_images = conv(random_images)
    print(f'Shape of convolution [BATCH_SIZE,EMBEDDING_DIMS,NUM_PATCHES,NUM_PATCHES] {convoluted_random_images.shape}')
    flatten = nn.Flatten(start_dim=2, end_dim=3)
    flattened_convoluted_random_images = flatten(convoluted_random_images)
    print(f'Shape of flattened [BATCH_SIZE,EMBEDDING_DIMS,NUM_PATCHES * NUM_PATCHES] {flattened_convoluted_random_images.shape}')

    class_token_embeddings = nn.Parameter(torch.rand((BATCH_SIZE, EMBEDDING_DIMS, 1), requires_grad  = True))
    print(f'Shape of token embeddings [BATCH_SIZE, 1, EMBEDDING_DIMS] {list(class_token_embeddings.shape)}')

    images_with_embedding = torch.cat((class_token_embeddings, flattened_convoluted_random_images), dim = 2)
    print(f'Shape of image with embeddings  [BATCH_SIZE, EMBEDDING_DIMS, NUM_PATCHES+1] {images_with_embedding.shape}')

    position_embedding = nn.Parameter(torch.rand((BATCH_SIZE, EMBEDDING_DIMS, int(NUM_PATCHES) + 1)), requires_grad=True)
    print(f'Shape of position embeddings  [BATCH_SIZE, EMBEDDING_DIMS, NUM_PATCHES+1] {position_embedding.shape}')

    final_embedding = images_with_embedding + position_embedding
    print(f'Shape of final embeddings  [BATCH_SIZE, EMBEDDING_DIMS, NUM_PATCHES+1] {final_embedding.shape}')

class PatchEmbeddingLayer(nn.Module):
    def __init__(self, image_channels, patch_size, embedding_dims):
        super().__init__()
        self.image_channels = image_channels
        self.patch_size = patch_size
        self.embedding_dims = embedding_dims
    
        self.conv = nn.Conv2d(in_channels = image_channels,
                 out_channels=embedding_dims,
                 kernel_size=patch_size,
                 stride=patch_size)
        self.flatten = nn.Flatten(start_dim=1, end_dim=2)
        self.class_tokens = nn.Parameter(torch.rand((BATCH_SIZE, 1, embedding_dims), requires_grad  = True))
        self.position = nn.Parameter(torch.rand((BATCH_SIZE, int(NUM_PATCHES) + 1, embedding_dims)), requires_grad=True)
        
    def forward(self, x):
        # print(f'Input size {x.shape}')
        x = self.conv(x)
        # print(f'Conv size {x.shape}')
        x = rearrange(x, 'N C H W -> N (H W) C')
        # print(f'Rearragne + flatten size {x.shape}')
        # print(self.class_tokens.size())
        class_flat_conv_x = torch.cat((self.class_tokens, x), dim=1)
        # print(class_flat_conv_x.size())
        # print(f'Append class token size {class_flat_conv_x.shape}')
        return class_flat_conv_x + self.position

patch_embedding_layer = PatchEmbeddingLayer(image_channels=IMAGE_CHANNELS, patch_size=PATCH_SIZE, embedding_dims=IMAGE_CHANNELS * PATCH_SIZE ** 2)
random_images, random_labels = next(iter(test_dataloader))
patch_embeddings = patch_embedding_layer(random_images)

class MultiHeadSelfAttentionBlock(nn.Module):
    def __init__(self,
                 embedding_dims = 768,
                 num_heads = 12,
                 attn_dropout = 0.0):
        super().__init__()

        self.embedding_dims = embedding_dims
        self.num_heads = num_heads
        self. attn_dropout = attn_dropout

        self.norm = nn.LayerNorm(normalized_shape=embedding_dims)

        self.mutlihead_attn = nn.MultiheadAttention(num_heads= num_heads, 
                                               embed_dim=embedding_dims,
                                               dropout=attn_dropout,
                                               batch_first=True)

    def forward(self, x):
        x = self.norm(x)
        attn_output, attn_output_weights = self.mutlihead_attn(x,x,x, need_weights=False)
        return attn_output

mha = MultiHeadSelfAttentionBlock()
print(f'Shape of the input [batch_size, num_patches+1, embedding_dims] Patch Embeddings {list(patch_embeddings.shape)}')
print(f'Shape of the output from MSA Block [batch_size, num_patches+1, embedding_dims ] {list(mha(patch_embeddings).shape)}')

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
                 embedding_dims = 768,
                 perceptron_drop = 0.1,
                 attn_drop = 0.0,
                 hidden_size = 3072,
                 heads = 12):
        super().__init__()

        self.msa = MultiHeadSelfAttentionBlock(embedding_dims=embedding_dims, num_heads=heads, attn_dropout=attn_drop)
        self.mlp = Perceptron(embedding_dims=embedding_dims, size=hidden_size, dropout=perceptron_drop)

    def forward(self, x):
        x = self.msa(x) + x
        x = self.mlp(x) + x

        return x

class ViT(nn.Module):
    def __init__(self, 
                    img_size = 32,
                    image_channels = 3,
                    patch_size = 16,
                    embedding_dims = 768,
                    depth = 12,
                    perceptron_drop = 0.1,
                    attn_drop = 0.0,
                    hidden_size = 3072,
                    heads = 12,
                    num_classes = 10):
          super().__init__()

          self.patch = PatchEmbeddingLayer(image_channels=image_channels,
                                           patch_size=patch_size,
                                           embedding_dims=embedding_dims)

          self.trans = nn.Sequential(*[TransformerBlock(
              embedding_dims=embedding_dims,
              perceptron_drop=perceptron_drop,
              attn_drop=attn_drop,
              hidden_size=hidden_size,
              heads=heads) for _ in range(depth)]
            )

          self.classifier = nn.Sequential(
                  nn.LayerNorm(embedding_dims),
                  nn.Linear(in_features=embedding_dims,
                            out_features=num_classes))

    def forward(self, x):
        x = self.patch(x)
        x = self.trans(x)[:,0]
        x = self.classifier(x)
        return x


classes = ('plane', 'car', 'bird', 'cat',
           'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

import torch.optim as optim
criterion = nn.CrossEntropyLoss()
vit = ViT()
vit.to(device)
trained = False
optimizer = optim.SGD(vit.parameters(), lr=0.001, momentum=0.9)
def train():
    for epoch in range(35):  

        running_loss = 0.0
        running_accurate = 0
        data_loader = tqdm(train_dataloader, file=sys.stdout)
        for i, data in enumerate(data_loader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)

            optimizer.zero_grad()

            outputs = vit(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            #print(outputs)
            # print(labels)
            running_accurate += torch.eq(torch.max(outputs, 1)[1], labels).sum()

            running_loss += loss.item()
            #if i % 200 == 199:    
            #    print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 200:.3f}')
            #    running_loss = 0.0
            data_loader.desc = "[train epoch {}] loss: {:.3f}, acc: {:.3f}".format(epoch,
                                                                        running_loss / (i + 1),
                                                                        running_accurate / (BATCH_SIZE*(i+1)))
train()
trained = True
print('Finished Training')

PATH = './cifar_net.pth'
torch.save(vit.state_dict(), PATH)

dataiter = iter(test_dataloader)
images, labels = next(dataiter)
images = images.to(device)

# imshow(torchvision.utils.make_grid(images))
print('GroundTruth: ', ' '.join(f'{classes[labels[j]]:5s}' for j in range(4)))
if not trained:
    vit.load_state_dict(torch.load(PATH))
outputs = vit(images)

_, predicted = torch.max(outputs, 1)

print('Predicted: ', ' '.join(f'{classes[predicted[j]]:5s}'
                              for j in range(4)))


correct_pred = {classname: 0 for classname in classes}
total_pred = {classname: 0 for classname in classes}

correct = 0
total = 0
with torch.no_grad():
    for data in test_dataloader:
        inputs, labels = data[0].to(device), data[1].to(device)
        outputs = vit(inputs)
        _, predictions = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predictions == labels).sum().item()
        for label, prediction in zip(labels, predictions):
            if label == prediction:
                correct_pred[classes[label]] += 1
            total_pred[classes[label]] += 1


print(f'Accuracy of the network on the 10000 test images: {100 * correct // total} %')
for classname, correct_count in correct_pred.items():
    accuracy = 100 * float(correct_count) / total_pred[classname]
    print(f'Accuracy for class: {classname:5s} is {accuracy:.1f} %')
