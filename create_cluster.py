#!/usr/bin/env python3

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import torch
import ctypes
from typing import cast
from sklearn.cluster import HDBSCAN
import matplotlib as matplotlib
import SDPclustering as sdpclustering

class nodeStruct(ctypes.Structure):
    _fields_ = [("deg", ctypes.c_uint),
                ("neigh", ctypes.POINTER(ctypes.c_uint)),
                ("s", ctypes.POINTER(ctypes.c_double))]

class graphStruct(ctypes.Structure):
    _fields_ = [("numNodes", ctypes.c_uint),
                ("numEdges", ctypes.c_uint),
                ("perm", ctypes.POINTER(ctypes.c_uint)),
                ("node", ctypes.POINTER(nodeStruct))]

def spectral_clustering(adjacency_matrix: torch.Tensor, k: int):
    pass
    return torch.Tensor()

def get_closest_distance(nodes, distances: dict[int, list[int]], clusters: list[int]):
    best_distances = np.ones(len(nodes))
    best_distances *= np.inf
    best_distances_index = np.zeros(len(nodes))
    for n in nodes:
        current_best = best_distances[n]
        for i in clusters:
            try:
                current_distance = distances[n][i]
                if current_distance < current_best:
                    current_best = distances[n][i]
                    best_distances_index[n] = i
            except KeyError:
                print(f'Could not find path between {n} and {i}')
    return best_distances_index


def get_start_clusters(graph: nx.Graph, k: int) -> list[int]:
    rng = np.random.default_rng()
    first_index = rng.integers(len(graph.nodes))
    all_possible_indices = list(range(len(graph.nodes)))
    indices = [first_index]
    distances = dict(nx.all_pairs_dijkstra_path_length(graph))

    for _i in range(k-1):
        closest_cluster = get_closest_distance(graph.nodes(), distances, indices)
        closest_cluster[indices] = 0 # No probability for already picked indices
        closest_cluster_no_nan = np.nan_to_num(closest_cluster) # No nan
        probabilities = closest_cluster_no_nan/sum(closest_cluster_no_nan)
        new_index = rng.choice(all_possible_indices, size=1, p=probabilities)
        indices.append(new_index[0])
    return indices



def graph_kmeans(graph: nx.Graph, k: int) -> list[int]:
    distances = dict(nx.all_pairs_dijkstra_path_length(graph))
    clusters = get_start_clusters(graph, k)
    stable = 0
    trust = 10
    max_iter = 100
    for _i in range(max_iter):
        new_partition = get_closest_distance(graph.nodes, distances, clusters)
        new_clusters = list()
        for c in clusters:
            nodes_in_cluster = np.where(new_partition == c)[0]
            sub_g = graph.subgraph(nodes_in_cluster)
            page_rank = nx.pagerank(sub_g,weight='weight')
            cluster_center = max(page_rank, key=page_rank.get)
            new_clusters.append(cluster_center)
        if sorted(clusters) == sorted(new_clusters):
            stable += 1
        else:
            stable = 0
        if stable == trust:
            break
        clusters = new_clusters
    return clusters


def pr_kmeans_clustering(adjacency_matrix: torch.Tensor, k: int, path: str):
        g = nx.from_numpy_array(1/adjacency_matrix.detach().numpy())
        distances = dict(nx.all_pairs_dijkstra_path_length(g))
        clusters = graph_kmeans(g, k)
        assignment = get_closest_distance(g.nodes(), distances, clusters)
        colors = np.zeros(len(g.nodes))
        for i,c in enumerate(assignment):
            colors[i] = c
        pos = nx.kamada_kawai_layout(g, weight='weight')
        nx.draw(g, pos=pos, node_color=assignment, with_labels = True)
        plt.savefig(path, dpi=600)
        plt.clf()
        return assignment


def sdp(adjacency_matrix, k):
    adjacency_matrix = adjacency_matrix[1:, 1:]
    adj = adjacency_matrix.detach().numpy()
    plt.matshow(adj) #, norm=matplotlib.colors.LogNorm())
    print(np.linalg.matrix_rank(adj))
    plt.colorbar()
    plt.show()
    shape = adj.shape
    flat = adj.flatten()
    idx = np.argsort(flat)[:-1000]
    flat[idx] = 0
    adj = flat.reshape(shape)
    print(np.linalg.matrix_rank(adj))
    g = nx.from_numpy_array(adj.T)
    max_diff, eigen_values, embeddings = sdpclustering.get_embeddings(g, 40, 100, 0, None)
    hdb = HDBSCAN(min_cluster_size=20)
    hdb.fit(embeddings)
    plt.clf()
    nx.draw(g, pos=nx.kamada_kawai_layout(g), node_color=hdb.labels_)
    plt.show()
    return embeddings


def create_cluster(adjacency_matrix: torch.Tensor, technique: str, k: int, path: str):
    if technique == 'spectral':
        return spectral_clustering(adjacency_matrix, k)
    elif technique == 'sdp':
        return sdp(adjacency_matrix, k)
    elif technique=='kmeans':
        return pr_kmeans_clustering(adjacency_matrix, k, path)

