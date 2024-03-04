#!/usr/bin/env python3
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.animation as animation
from torchvision.utils import save_image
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
