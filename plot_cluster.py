import numpy as np
import matplotlib.pyplot as plt
import cv2
import pandas as pd
from skimage.color import rgb2gray
from skimage import data, exposure, img_as_float
from PIL import Image
import glob
from fpdf import FPDF
import os
import shutil
def split_image(image, number_blocks):
    height, width = image.shape[:2]
    block_size = int(min(height, width) / number_blocks)
    block_images = []
    for i in range(number_blocks):
        for j in range(number_blocks):
            x1, y1 = i * block_size, j * block_size
            x2, y2 = x1 + block_size, y1 + block_size
            block_image = image[x1:x2, y1:y2]
            block_images.append(block_image)
    return block_images, height, width

def rgb2gray(rgb):
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
    return gray

def plot_labels(image, label_list, number_blocks):
    img = cv2.imread(image)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (224, 224))
    block_images, rows, cols = split_image(img, number_blocks)
    labels = set(label_list)
    print('Number of clusters:', len(labels))
    for label in labels:
        print(label)
        fig = plt.figure(figsize=(6, 6))
        m, n = 14, 14
        subfigs = fig.subfigures(ncols=m, nrows=n)
        images = []
        id = 0
        for i in range(m):
            for j in range(n):
                axs = subfigs[i][j].subplots()
                data = block_images[id]
                if label_list[id] == label:
                    images.append(axs.imshow(data))
                else:
                    data = rgb2gray(data)
                    images.append(axs.imshow(data, cmap = 'gray', alpha = 0.6))
                axs.label_outer()
                axs.axis('off')
                subfigs[i][j].set_facecolor('black')
                id += 1
        plt.tight_layout()
        plt.savefig('./result/'+str(int(label))+'.jpg')
        plt.show()
        plt.close(fig)




