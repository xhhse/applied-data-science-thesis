#!/usr/bin/env python3
import argparse
import torch
from torch import nn
from einops import rearrange
from utils import highlight_grid, plot_confusion_matrix
from torchvision import transforms
from torchvision.transforms import v2
from create_cluster import create_cluster
import matplotlib.pyplot as plt
import numpy as np
import random
from model import ViT, get_logreg_model, ViT_study
from PIL import Image
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.cluster import HDBSCAN, DBSCAN, OPTICS
from get_data import get_data_set, get_classes_transforms
import matplotlib._color_data as mcd
import seaborn as sns
from fpdf import FPDF
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
from plot_cluster import plot_labels
import os
import glob
from PyPDF2 import PdfFileMerger
import csv

plt.rcParams.update({
    "font.family": "Latin Modern Roman"
})

def print_n_first_inputs(test_dataloader, device, model, classes, n):
    dataiter = iter(test_dataloader)
    images, labels = next(dataiter)
    images = images.to(device)

    print('GroundTruth: ', ' '.join(f'{classes[labels[j]]:5s}' for j in range(n)))
    outputs = model(images)

    _, predicted = torch.max(outputs, 1)

    print('Predicted: ', ' '.join(f'{classes[predicted[j]]:5s}'
                                  for j in range(n)))


def test(test_dataloader, device, model, classes, pretrained=False):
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
            if pretrained:
                outputs = model(inputs).logits
            else:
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

    print(f'Accuracy of the network on the test images: {100 * correct / total: .3f} %')
    class_dict = {}
    for classname, correct_count in correct_pred.items():
        accuracy = 100 * float(correct_count) / total_pred[classname]
        print(f'Accuracy for class: {classname:5s} is {accuracy:.2f} %')
        class_dict[classname] = accuracy

    cf_matrix = confusion_matrix(true_label, pred_label)
    plot_confusion_matrix(conf_mat=cf_matrix,
                          colorbar=True,
                          show_absolute=True,
                          show_normed=True,
                          class_names=list(classes),
                          hide_ticks=False)
    plt.show()
    return true_label, pred_label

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
    images, label = data
    # print(images)
    images = images.to(device)
    patches = model.patch.forward(images)
    plot_titles = list()
    ts = list()
    ts.append(get_histogram(patches, 0))
    plot_titles.append('Patches')
    trans = model.trans
    weights_for_layers = list()
    for i, layer in enumerate(trans):
        out, weights = layer.msa.multihead_attn(
                patches, patches, patches, need_weights=True, average_attn_weights = False)
        ts.append(get_histogram(weights, 0))
        plot_titles.append(f'Attention weights layer {i}')
        ts.append(get_histogram(out, 0))
        plot_titles.append(f'Out layer {i}')
        after_mlp = layer.msa.forward(patches)
        plot_titles.append(f'MLP layer {i}')
        plt.imshow(after_mlp.detach().cpu().squeeze())
        plt.show()
        weights_for_layers.append(weights)
        ts.append(get_histogram(after_mlp, 0))
    n_ts = len(ts)
    fig, axes = plt.subplots(n_ts//5+1, 4, figsize=(15, 12))
    axes = axes.flatten()
    for i, data in enumerate(ts):
        sns.histplot(data, ax=axes[i], bins=100, kde=True)
        axes[i].set_title(plot_titles[i])
    plt.tight_layout()
    plt.show()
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


def get_histogram(mat, image_id):
    T = mat.clone().detach().requires_grad_(False)
    T = T[image_id].squeeze()
    T = torch.nn.functional.normalize(T, dim=1)

    T2 = torch.matmul(T, T.transpose(0,1))
    # Remove where i = j
    mask = ~torch.eye(T.size(0), dtype=torch.bool).to('cuda')
    return T2[mask].flatten().cpu()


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


def tuple_type(strings):
    strings = strings.replace("(", "").replace(")", "")
    mapped_int = map(int, strings.split(","))
    return tuple(mapped_int)


def get_label_pairs(label_pair, img_path, true_label, pred_label):
    label_1, label_2 = label_pair
    #model.load_state_dict(torch.load(args.path))
    correct_pred = []
    incorrect_pred = []
    for i in range(len(true_label)):
        if true_label[i] == label_1:
            if pred_label[i] == label_1:
                correct_pred.append(img_path[i])
            if pred_label[i] == label_2:
                incorrect_pred.append(img_path[i])
    return correct_pred, incorrect_pred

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
            single = [rearrange(tensorimage, 'H W C -> 1 H W C'), torch.Tensor(1)]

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
                    fig1.savefig(str(h) + '.png', bbox_inches='tight', pad_inches=-0.1)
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
                    fig1.savefig(str(h) + '.png', bbox_inches='tight', pad_inches=-0.1)
                    plt.close()
            fig2 = plt.figure(figsize=(12, 8))
            fig2.canvas.manager.set_window_title(target[ind])
            original = Image.open(target[ind])
            fig2.add_subplot(3, 2, 1)
            plt.imshow(original)
            plt.axis('off')
            plt.title('original image: ' + target[ind])
            for head in range(heads):
                img = Image.open(str(head) + '.png')
                fig2.add_subplot(3, 2, head + 3)
                plt.imshow(img)
                plt.axis('off')
                plt.title('head: ' + str(head))
            fig2.tight_layout()
            if count == 0:
                fig2.savefig('Correct_' + str(ind) + '.pdf')
            else:
                fig2.savefig('Incorrect_' + str(ind) + '.pdf')
            plt.close()
        count += 1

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
    parser.add_argument('--label-pair', type=tuple_type, default=(1, 2), help='Label pairs for comparing clusterings')

    args = parser.parse_args()
    train_dataloader, test_dataloader, val_dataloader, classes = get_data_set(args.dataset, args.batch_size)
    image_height, image_width, image_channels = get_image_size(test_dataloader)
    n_classes = len(classes)
    print(n_classes)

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
    if args.process == 'analyze':
        image = Image.open(args.img)
        composed_transforms, classes = get_classes_transforms(args.dataset)
        input_tensor = composed_transforms['train'](image).unsqueeze(0).to(device)
        image_height = input_tensor.shape[2]
        image_width = input_tensor.shape[3]
        image_channels = input_tensor.shape[1]
    #if args.process == 'analyze' or args.process == 'eval':
    #    image = Image.open(args.img)
    #    composed_transforms, classes = get_classes_transforms(args.dataset)
    #    input_tensor = composed_transforms(image).unsqueeze(0).to(device)
    #    image_height = input_tensor.shape[2]
    #    image_width = input_tensor.shape[3]
    #    image_channels = input_tensor.shape[1]
    if args.process == 'analyze' or args.process == 'eval':
        pass
        # image = Image.open(args.img)
        # composed_transforms, classes = get_classes_transforms(args.dataset)
        # input_tensor = composed_transforms(image).unsqueeze(0).to(device)
        # image_height = input_tensor.shape[2]
        # image_width = input_tensor.shape[3]
        # image_channels = input_tensor.shape[1]

    image_height, image_width, image_channels = get_image_size(test_dataloader)
    image_size = (image_height, image_width, image_channels)
    patch_size = (args.patch_height, args.patch_width)
    print(n_classes)


    if args.logreg:
        model = get_logreg_model(image_size,
                       patch_size,
                       args.dimensions,
                       args.depth,
                       emb_drop=args.emb_drop,
                       heads=args.heads,
                       num_classes=n_classes)
    else:
        x = {'image_size': image_size, 'patch_size': patch_size, 'dimensions': args.dimensions,
             'depth': args.depth, 'emb_drop': args.emb_drop, 'heads': args.heads, 'num_classes': n_classes}
        print(x)
        model = ViT(image_size,
                  patch_size,
                  args.dimensions,
                  args.depth,
                  heads = args.heads,
                  emb_drop = args.emb_drop,
                  num_classes=n_classes)

    model.load_state_dict(torch.load(args.path))
    model.to(device)

    if args.process == 'eval':
        test(test_dataloader, device, model, classes)
        model.load_state_dict(torch.load(args.path))
        true_label, pred_label = test(test_dataloader, device, model, classes)
        cf_matrix = confusion_matrix(true_label, pred_label)
        plot_confusion_matrix(conf_mat=cf_matrix,
                              colorbar=True,
                              show_absolute=True,
                              show_normed=True,
                              class_names=list(classes),
                              hide_ticks=False)
        plt.show()

    elif args.process == 'find_image':
        composed_transforms, classes = get_classes_transforms(args.dataset)
        find_image(model, args.path, composed_transforms, device)
    elif args.process == 'analyze':
        model.eval()
        # path='./data/flower_photos/tulips/132538272_63658146d9_n.jpg'
        path = './data/flower_photos/sunflowers/1022552002_2b93faf9e7_n.jpg' # The sunflower
        # path='./data/flower_photos/tulips/14957470_6a8c272a87_m.jpg' # The tulips
        # path = './data/flower_photos/roses/6241886381_cc722785af.jpg' # Rose 1
        # path = './data/flower_photos/roses/16051111039_0f0626a241_n.jpg' # Rose 2
        # Terrible image
        # path = './data/flower_photos/sunflowers/1043442695_4556c4c13d_n.jpg'
        # path = './data/flower_photos/sunflowers/14741813010_5d44e33088_n.jpg'
        # path = 'test.png'
        # path = './data/flower_photos/roses/7865295712_bcc94d120c.jpg'
        composed_transforms, classes = get_classes_transforms(args.dataset)
        cluster_method = 'sdp'
        with torch.no_grad():
            directory = 'result'
            dir_path = os.path.dirname(os.path.realpath(__file__))
            result_path = os.path.join(dir_path, directory)
            if os.path.isdir(result_path):
                files = glob.glob('./result/*')
                for f in files:
                    os.remove(f)
                os.rmdir(result_path)
                os.makedirs(result_path)
            else:
                os.makedirs(result_path)
            image = Image.open(path)
            # image = Image.open(path).convert('RGB')

            mean = np.asarray([0.46545458, 0.4257078, 0.3047903])
            std = np.asarray([0.297482, 0.26868078, 0.29245248])
            random.seed(1)
            print(composed_transforms)
            tfs = composed_transforms['val']
            undo_tfs = v2.Compose(
                    [
                        v2.Normalize( mean=-mean/std, std=1/std),
                        v2.ToImage()
                    ]
                )
            tensorimage = tfs(image).unsqueeze(0).to(device)

            logits = model(tensorimage).cpu()
            _, pred = torch.max(logits, 1)
            prob = torch.nn.functional.softmax(logits, dim = 1)[0]
            print('The predictive probability:', prob)
            input_image = tfs(image)
            single = [rearrange(input_image, 'H W C -> 1 H W C'), torch.Tensor(1)]
            att_weights = get_attention(device, single, model)
            mat = att_weights[0][0][0]
            plt.imshow(mat.detach().cpu())
            plt.show()
            threshold, Q_value, label, node_list = create_cluster(mat.cpu(), cluster_method, 3, f'./images/{0}/cluster_{0}.png')
            transformed_image = rearrange(undo_tfs(tensorimage).cpu().squeeze(), 'C H W -> H W C')
            plot_labels(np.array(transformed_image), label, number_blocks=14)

    elif args.process == 'study_tokens':
        path = './data/flower_photos/sunflowers/1022552002_2b93faf9e7_n.jpg'
        composed_transforms, classes = get_classes_transforms(args.dataset)
        #running_time = 100

        with torch.no_grad():
            model.eval()
            image = Image.open(path)
            mean = np.asarray([0.46545458, 0.4257078, 0.3047903])
            std = np.asarray([0.297482, 0.26868078, 0.29245248])
            #random.seed(1)
            linear_weights = model.classifier.linear.weight.detach().cpu()
            # print(model.classifier.linear.weight.shape)
            # plt.imshow()
            # ax = plt.gca()
            # ax.set_xlim([0, 100])
            # ax.set_ylim([0.0, 5.0])
            # plt.tight_layout()
            # plt.show()
            we = rearrange(linear_weights, 'p (q n)  -> n (q p)', n=196)
            for i in we:
                print(np.linalg.norm(i))
            res = np.zeros((196, 196))
            for ri0, rd0 in enumerate(we):
                for ri1, rd1 in enumerate(we):
                    res[ri0][ri1] = np.inner(rd0, rd1) / (np.linalg.norm(rd0) * np.linalg.norm(rd0))
            # for i in range(196):
            #     res[i][i] = 0.214
            plt.imshow(res)
            plt.colorbar()
            plt.show()

            tfs = composed_transforms['val']
            tensorimage = tfs(image).unsqueeze(0).to(device)
            logits = model(tensorimage).cpu()[0]

            print('Without removing', logits)

            model_token = ViT_study(image_size,
                                    patch_size,
                                    args.dimensions,
                                    args.depth,
                                    heads=args.heads,
                                    emb_drop=args.emb_drop,
                                    num_classes=n_classes)

            model_token.load_state_dict(torch.load(args.path))
            model_token.to(device)
            model_token.eval()

            logits = model_token(tensorimage).cpu()[0]

            print('Removing: ', logits)




    elif args.process == 'SDP':
        # worst
        # image = Image.open(r'./data/flower_photos/tulips/132538272_63658146d9_n.jpg')
        # best
        # image = Image.open(r'./data/flower_photos/daisy/169371301_d9b91a2a42.jpg')
        # correct sunflower
        # image = Image.open(r'./data/flower_photos/sunflowers/4932736308_827012cff2.jpg')
        # image = Image.open(r'./data/flower_photos/sunflowers/3001536784_3bfd101b23_n.jpg')
        # image = Image.open(r'./data/flower_photos/sunflowers/6606753075_72ee32aa30_m.jpg')
        # Incorrect Sunflower
        # image = Image.open(r'./data/flower_photos/sunflowers/15054752730_fcf54d475e_m.jpg')
        # image = Image.open(r'./data/flower_photos/sunflowers/22203670478_9ec5c2700b_n.jpg')
        # image = Image.open(r'./data/flower_photos/sunflowers/4528959364_fa544b0f4e_m.jpg')
        # Random
        #image = Image.open(r'./data/flower_photos/tulips/466409031_4c10294db5_m.jpg')
        # image = Image.open(r'./data/flower_photos/tulips/16862351376_f0fcc6fc91_n.jpg')
        # image = Image.open(r'./data/flower_photos/tulips/6934951920_d43ff8b78d.jpg')
        # image = Image.open(r'./data/flower_photos/sunflowers/15243175532_ac28c48e14_m.jpg')
        # image = Image.open(r'./data/flower_photos/sunflowers/4989952542_35f2cdd5e2_n.jpg')
        # image = Image.open(r'./data/flower_photos/daisy/5665838969_fe217988b9_m.jpg')
        # image = Image.open(r'./data/flower_photos/daisy/14163875973_467224aaf5_m.jpg')
        # image = Image.open(r'./data/flower_photos/daisy/20773528301_008fcbc5a1_n.jpg')
        #image_path = './data/flower_photos/dandelion/5776879272_95008399c3.jpg'
        image_path = 'test.png'
        image = Image.open(image_path)

        # Noise
        # randomnoise = np.random.normal(0, 1, (244,244,3))_
        # matrix = np.random.randint(256, size=(244,244,3))
        # image = Image.fromarray(matrix.astype(np.uint8))
        # plt.imshow(image)
        # plt.show()
        image = Image.open(r'./data/flower_photos/sunflowers/1022552002_2b93faf9e7_n.jpg')
        # randomnoise = np.random.normal(0, 1, (244,244,3))
        #matrix = np.random.randint(256, size=(244,244,3))
        #image = Image.fromarray(matrix.astype(np.uint8))
        # plt.imshow(image)
        # plt.show()

        mean = [0.46545458, 0.4257078, 0.3047903]
        std = [0.297482, 0.26868078, 0.29245248]
        seed = 1
        random.seed(seed)
        torch.manual_seed(seed)
        tfs = transforms.Compose([transforms.RandomResizedCrop(224),
                                         transforms.ToTensor(),
                                         transforms.Normalize(mean, std)])
        tensorimage = tfs(image)

        # tensorimage = next(iter(test_dataloader))[0][0]
        single = [rearrange(tensorimage, 'H W C -> 1 H W C') , torch.Tensor(1)]
        att_weights = get_attention(device, single, model)
        mat = att_weights[0][0][0]
        # for l in att_weights[0][0]:
        #     plt.matshow(l.cpu().detach().numpy())
        #     plt.show()

        some_data = next(iter(test_dataloader))


        # TODO: fix type
        # TODO: set return type of create_cluster
        embeddings = create_cluster(mat.cpu(),'louvain', 3, f'./images/{0}/cluster_{0}.png')



        plot_labels(image_path, embeddings, number_blocks = 14)
        # plt.matshow(embeddings)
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
        hdb = HDBSCAN(min_cluster_size=5)
        hdb.fit(embeddings)
        # db = DBSCAN(eps=0.25, min_samples=2).fit(embeddings)
        # op = OPTICS(min_samples=2).fit(embeddings)
        colors_list = list(mcd.XKCD_COLORS.values())
        c = [colors_list[i] for i in hdb.labels_]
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
            ax.scatter([x[0] for x in embeddings], [x[1] for x in embeddings], [x[2] for x in embeddings], c=c)
            ax.set_xlabel('0th dim')
            ax.set_ylabel('1st dim')
            ax.set_zlabel('2nd dim')
            plt.show()
        labels = some_data[1]
        pred = model(some_data[0].to(device))
        print(*hdb.labels_, sep=", ")
        plt.imshow(image)
        plt.show()
        scores = list()
        for i in range(1,10):
            kmeans = KMeans(init='k-means++', n_clusters=i)
            clusters = kmeans.fit(embeddings)
            scores.append(clusters.inertia_)

        plt.plot(range(1,10), scores)
        plt.title("Worst image clustering result")
        plt.savefig('test.pdf')
        #plt.show()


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
    elif args.process == 'plot_clustering':
        model.load_state_dict(torch.load(args.path))
        true_label, pred_label = test(test_dataloader, device, model, classes)
        img_path = torch.load('test_image.pth')
        correct_pred, incorrect_pred = get_label_pairs(args.label_pair, img_path, true_label, pred_label)
        print(correct_pred, incorrect_pred)
        plot_clusterings(incorrect_pred, correct_pred, device, model, args.heads)
    elif args.process == 'plot_graph':
        import networkx as nx
        path = r'./data/flower_photos/sunflowers/1022552002_2b93faf9e7_n.jpg'
        # path = r'./data/flower_photos/tulips/14957470_6a8c272a87_m.jpg'
        # threshold = 0.00510204081632653
        threshold = 0.025510204081632654
        image = Image.open(path)
        # randomnoise = np.random.normal(0, 1, (244,244,3))
        #matrix = np.random.randint(256, size=(244,244,3))
        #image = Image.fromarray(matrix.astype(np.uint8))
        # plt.imshow(image)
        # plt.show()

        mean = [0.46545458, 0.4257078, 0.3047903]
        std = [0.297482, 0.26868078, 0.29245248]
        seed = 1
        random.seed(seed)
        torch.manual_seed(seed)
        tfs = transforms.Compose([transforms.RandomResizedCrop(224),
                                         transforms.ToTensor(),
                                         transforms.Normalize(mean, std)])
        tensorimage = tfs(image)

        # tensorimage = next(iter(test_dataloader))[0][0]
        single = [rearrange(tensorimage, 'H W C -> 1 H W C') , torch.Tensor(1)]
        att_weights = get_attention(device, single, model)
        mat = att_weights[0][0][0]
        adj = mat.cpu().detach().numpy().T.copy()
        adj[adj < threshold] = 0
        g = nx.from_numpy_array(adj, create_using=nx.DiGraph)
        model.load_state_dict(torch.load(args.path))
        pos = nx.nx_agraph.graphviz_layout(g, prog='sfdp', root=None)
        colors_list = [(0.0000, 0.1262, 0.3015), (0.4790, 0.4767, 0.4691), (1.0000, 0.9169, 0.2731)] #list(mcd.XKCD_COLORS.values())
        community = torch.load('community.pth')
        labels = np.zeros(196, dtype=np.uint64)
        for com_i, com in enumerate(community):
            for in_com_ind in com:
                labels[in_com_ind] = com_i

        c = [colors_list[i] for i in labels]
        cmap = sns.color_palette("plasma", as_cmap=True)
        max_val = np.max(adj)
        min_val = np.min(adj)
        diff_val = max_val-min_val
        edge_colors = list()
        edge_color_dict = dict()
        for u,v,a in g.edges(data=True):
            color = cmap((a['weight']-min_val)/diff_val)
            edge_colors.append(color)
            # r,g,b,a = color
            # a['color'] = f'#{round(255*r):02x}{round(255*g):02x}{round(255*b):02x}'
            edge_color_dict[(u,v)] = color
        # print(edge_color_dict)
        # nx.set_edge_attributes(g, edge_color_dict)
        nx.draw(g, pos=pos, arrows=True, node_color=labels, edge_color=edge_colors, with_labels=True)
        # edge_labels=dict([((u,v,),round(d['weight'],2))
        #              for u,v,d in g.edges(data=True)])
        # nx.draw_networkx_edge_labels(g,pos,edge_labels=edge_labels)
        # plt.savefig('thegraph3.png', dpi=1200
        new_path = path.replace('/', '').replace(',', '') + '.png'
        print(new_path)
        plt.savefig(new_path, dpi=300)


if __name__ == '__main__':
    main()
