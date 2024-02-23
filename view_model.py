#!/usr/bin/env python3
import torch

def generate_animation(att_weights):
    frames = list()
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import matplotlib.animation as animation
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
