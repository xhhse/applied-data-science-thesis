#!/usr/bin/env python3

import networkx as nx
from graphkmeans import GraphKMeans
from  plt_util import graph_parition_plot
import numpy as np

def spectral_clustering(adjacency_matrix, k):
    pass


def create_cluster(adjacency_matrix, technique: str, k: int):
    if technique == 'spectral':
        return spectral_clustering(adjacency_matrix, k)
    else:
        print(adjacency_matrix.detach().numpy())
        g = nx.from_numpy_array(1/adjacency_matrix.detach().numpy())
        g_kmeans = GraphKMeans(g,k, n_iter=100, centrality_method='page_rank')
        d = g_kmeans.fit()
        draw = graph_parition_plot(g,d)
        draw.draw_graph_partition()

