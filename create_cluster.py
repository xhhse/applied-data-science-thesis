#!/usr/bin/env python3

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import torch
import ctypes
from typing import cast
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
    adj = adjacency_matrix.detach().numpy()
    adj[adj<np.median(adj)] = 0
    g = nx.from_numpy_array(adj)
    max_diff, eigen_vectors, embeddings = sdpclustering.get_embeddings(g, 40, 100, 0, None)
    print(max_diff)
    print(embeddings[0].size)
    return embeddings
    # with open('g2.txt', 'w') as f:

    #     for a in g.nodes():
    #         for b in g.neighbors(a):
    #             f.write(f'{a} {b}\n')
    # num_nodes = g.number_of_nodes()
    # num_edges = g.number_of_edges()
    # nodes = list()

    # for node in g.nodes():
    #     # Example to create a nodeStruct
    #     # num_s = 0
    #     # a_node.s = (ctypes.c_double * num_s)(*range(num_s))
    #     a_node = nodeStruct()
    #     # This is always an int since we call with a single nodnum_nodese
    #     a_node.deg = cast(int, g.degree(node))
    #     neighbors = g.neighbors(node)
    #     a_node.neigh = (ctypes.c_uint * a_node.deg)(*neighbors)
    #     nodes.append(a_node)
    # # Example to create a graphStruct with one node
    # a_graph = graphStruct()
    # a_graph.numNodes = num_nodes
    # a_graph.numEdges = num_edges
    # a_graph.perm = (ctypes.c_uint * num_nodes)(*range(num_nodes))  # Example with single element
    # nodes_array_mem = nodeStruct* len(nodes)
    # nodes_array = nodes_array_mem(*nodes)

    # a_graph.node = ctypes.pointer(nodes_array[0])

    # lib = ctypes.CDLL('./libSDPclustering.o')

    # lib.getembeddings(ctypes.byref(a_graph), 0, 1000, 0)




def create_cluster(adjacency_matrix: torch.Tensor, technique: str, k: int, path: str):
    if technique == 'spectral':
        return spectral_clustering(adjacency_matrix, k)
    elif technique == 'sdp':
        return sdp(adjacency_matrix, k)
    elif technique=='kmeans':
        return pr_kmeans_clustering(adjacency_matrix, k, path)

