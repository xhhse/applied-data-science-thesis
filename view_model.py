#!/usr/bin/env python3
from posixpath import exists
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.animation as animation
from torchvision.utils import save_image
from torchvision.transforms import ToPILImage, Normalize
from einops import rearrange
import numpy as np
import os

def generate_animation(att_weights):
    frames = list()
    fig = plt.figure(figsize=(16, 10))
    for n,d in enumerate(att_weights):
        artists = []
        for i in range(12):
            ax = fig.add_subplot(3, 4, i+1)
            mat = d[0] # Image 0
            rank = torch.linalg.matrix_rank(mat[i])
            ax.imshow(mat[i].detach().cpu().numpy())
            ax.set_xlabel(f'i: {i}') # (f'i: {i}: rank: {rank.detach().cpu()}')
            artists.append(ax)
        frames.append(artists)
    ani = animation.ArtistAnimation(fig, frames, interval=200, blit=False, repeat_delay=1000)
    ani.save(filename="/tmp/pillow_example.gif", writer="pillow")
    ani.save('movie.mp4')


def visualize_patches(images, image_size, patch_size, label, image_index=0, show=False):
    if not os.path.exists('images'):
        os.mkdir('images')
    if not os.path.exists(f'images/{image_index}'):
        os.mkdir(f'images/{image_index}')
    image_height, image_width, image_channels = image_size
    patch_height, patch_width = patch_size
    image_transform = ToPILImage()
    mean = np.asarray([0.46545458, 0.4257078, 0.3047903])
    std = np.asarray([0.297482, 0.26868078, 0.29245248])
    inv_normalize = Normalize(
        mean=-mean/std,
        std=np.ones(3)/std
        )
    plt.imshow(image_transform(inv_normalize(images[image_index])))
    if show:
        plt.show()
    else:
        plt.savefig(f'./images/{image_index}/{label}.png', dpi=600)
        plt.clf()
    num_height = image_height//patch_height
    num_width = image_width//patch_width

    patches = rearrange(images,
                        'N C (H P1) (W P2) -> N H W P1 P2 C',
                        P1=patch_height,
                        P2=patch_width)
    for w in range(num_width):
        for h in range(num_height):
            index = h * num_width + w + 1
            plt.subplot(num_width, num_height, index)
            plt.imshow(image_transform(inv_normalize(rearrange(patches[image_index][h][w], 'H W C -> C H W'))))
            plt.axis('off')
    if show:
        plt.show()
    else:
        plt.savefig(f'./images/{image_index}/image_split.png', dpi=600)
        plt.clf()


def generate_videos(images, att_weights):
    root = './tmp/attention'
    try:
        os.mkdir(root)
    except FileExistsError:
        pass # Ignore, directory exists already
    for image_index, image in enumerate(images):
        save_image(image, f'{root}/{image_index}/{0:4d}.png')
        for layer_index,layer_data in enumerate(att_weights):
            fig = plt.figure(figsize=(16, 10))
            fig.suptitle(f'layer {layer_index}')
            for i in range(12):
                ax = fig.add_subplot(3, 4, i+1)
                mat = layer_data[image_index][i]
                rank = torch.linalg.matrix_rank(mat)
                ax.imshow(mat.detach().cpu().numpy())
                ax.set_xlabel(f'i: {i}: rank: {rank.detach().cpu()}')
            fig.tight_layout()
            try:
                os.mkdir(f'{root}/{image_index}')
            except FileExistsError:
                pass # Ignore, directory exists already
            plt.savefig(f'{root}/{image_index}/{layer_index+1:4d}.png')
            plt.close()
