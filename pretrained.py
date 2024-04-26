from transformers import ViTImageProcessor, ViTForImageClassification, Trainer, TrainingArguments
from PIL import Image
from torchvision import transforms
from run_model import get_data_set
import requests
from train_model import train
from run_model import test
import torch
import os.path
import seaborn as sns
import matplotlib.pyplot as plt
from einops import rearrange
from create_cluster import create_cluster
import argparse

path = 'models/finetunedgooglevit.pth'
project_name = 'idk'

processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224')
traindl, testdl, valdl, classes = get_data_set('flower', 16)
print(len(next(iter(traindl))[0]))
model.to('cuda')
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

if not os.path.isfile(path):
    train(traindl,
          valdl,
          'cuda',
          optimizer,
          model,
          criterion,
          128,
          16,
          path,
          project_name)
else:
    model.load_state_dict(torch.load(path))

print(classes)
# test(testdl, 'cuda', model, classes)
parser = argparse.ArgumentParser(description='Process image.')
parser.add_argument('--image', help='Path to image')
parser.add_argument('--label', help='Correct label for image')
args = parser.parse_args()
if args.image:
    image = Image.open(args.image)
    mean = [0.46545458, 0.4257078, 0.3047903]
    std = [0.297482, 0.26868078, 0.29245248]
    seed = 1
    tfs = transforms.Compose([transforms.RandomResizedCrop(224),
                                     transforms.ToTensor(),
                                     transforms.Normalize(mean, std)])
    tensorimage = tfs(image)
    batch_images = rearrange(tensorimage, 'C H W -> 1 C H W')
    if args.label:
        # TODO: translate label to id
        label = 1
    else:
        label = 1
    batch_labels = torch.tensor(label)
else:
    batch_images, batch_labels = next(iter(testdl))

out = model(batch_images.to('cuda'), output_attentions=True, output_hidden_states=True)
hidden_states = out['hidden_states']

corrs = [];
image_id = 0
for hs in hidden_states:
    T = hs.clone().detach().requires_grad_(False)
    T = T[image_id].squeeze()
    T = torch.nn.functional.normalize(T, dim=1)

    T2 = torch.matmul(T, T.transpose(0,1))
    # Remove where i = j
    mask = ~torch.eye(T.size(0), dtype=torch.bool).to('cuda')
    corrs.append(T2[mask].flatten().cpu())
print(len(corrs))
titles = [f"Histogram for layer {i}" for i in range(len(corrs))]
fig, axes = plt.subplots(4, 4, figsize=(15, 12))  # Adjust figsize as needed
axes = axes.flatten()
for i, data in enumerate(corrs):  # Replace your_data_list with your actual data
    sns.histplot(data, ax=axes[i], bins=100, kde=True)  # Adjust options as needed
    axes[i].set_title(titles[i])
plt.tight_layout()
axes[-1].imshow(rearrange(batch_images[image_id], 'c h w -> h w c'))
plt.show()

attns = out['attentions']
batch_size, num_heads, patch_size, sequence_length = attns[0].size()
for layer in attns:
    batch_size, num_heads, patch_size, sequence_length = layer.size()
    plt.imshow(layer[image_id][0].detach().cpu())
    plt.show()

for i in range(num_heads):
    create_cluster(attns[-1][image_id][i].detach().cpu(), 'infomap', 1, '')



# sns.histograms()


# logits = outputs.logits
# model predicts one of the 1000 ImageNet classes
# predicted_class_idx = logits.argmax(-1).item()
# print("Predicted class:", model.config.id2label[predicted_class_idx])
