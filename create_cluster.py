#!/usr/bin/env python3

import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
import ctypes
from typing import cast
from sklearn.cluster import HDBSCAN
import matplotlib as matplotlib
import SDPclustering as sdpclustering
import matplotlib._color_data as mcd
from infomap import Infomap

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


def get_adjmatrix(adjacency_matrix):
    adjacency_matrix = adjacency_matrix[1:, 1:]
    adj = adjacency_matrix.detach().numpy().T
    # fig, axs = plt.subplots(1, 2)
    # axs[0].imshow((adj + adj.T)/2) #, norm=matplotlib.colors.LogNorm())
    # axs[1].imshow(adj) #, norm=matplotlib.colors.LogNorm())
    # plt.colorbar()
    # plt.show()
    # shape = adj.shape
    # flat = adj.flatten()
    # idx = np.argsort(flat)[:-70]
    # flat[idx] = 0
    # adj = flat.reshape(shape)
    # adj[adj < np.median(adj)] = 0

    for i,row in enumerate(adj):
        # print(sorted(row))
        # sns.histplot(row, bins=80, kde=True, color='lightgreen', edgecolor='red')
        # plt.title(f'{i}')
        # plt.savefig(f'dist/{i}.png', dpi=300)
        # plt.clf()
        # print(np.max(row) - np.min(row))
        row[row <= 0.006122] = 0
    np.fill_diagonal(adj, 0)
    # upper = np.triu(adj)
    # lower = np.tril(adj)
    # upper[upper>0] = 1
    # lower[lower>0] = 1
    # difference = upper - lower.T
    # print(np.sum(difference, axis=None))
    return adj


def infomap(adjacency_matrix):
    adj = get_adjmatrix(adjacency_matrix)
    g = nx.from_numpy_array(adj, create_using=nx.DiGraph)
    infomapWrapper = Infomap("--two-level --directed")

    with open('graph.csv', 'w') as f:
        f.write('from,to,weight\n')
        for u,v,a in g.edges(data=True):
            _ = infomapWrapper.addLink(u, v, a['weight'])
            f.write(f'{u},{v},{a["weight"]}\n')
    infomapWrapper.run()
    with open('flow.csv', 'w') as f:
        f.write('from,to,flow\n')
        for u,v,flow in infomapWrapper.flow_links:
            f.write(f'{u},{v},{flow}\n')
    id2mod = {}
    for node in infomapWrapper.tree:
        if node.is_leaf:
            id2mod[node.node_id] = node.module_id -1
    # overflow = 1000
    for i in range(196):
        if i not in id2mod:
            id2mod[i] = -1 #overflow
            # overflow += 1
    with open('labels.csv', 'w') as f:
        f.write('node,label\n')
        for node, label in sorted(id2mod.items()):
            f.write(f'{node},{label}\n')
    pos = nx.nx_pydot.graphviz_layout(g, prog='sfdp', root=None)
    colors_list = list(mcd.XKCD_COLORS.values())
    edge_colors = get_edge_colors(g, adj)
    labels = [colors_list[mod] for id,mod in sorted(id2mod.items())]
    plt.figure(figsize=(11.7,8.3))
    nx.draw(g, pos=pos, arrows=True, node_color=labels, edge_color=edge_colors, with_labels=True)
    plt.savefig('nx_graph.png', dpi=600)
    plt.show()
    return labels


def get_edge_colors(g, adj):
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
    return edge_colors


def sdp(adjacency_matrix, k):
    adj = get_adjmatrix(adjacency_matrix)
    g = nx.from_numpy_array(adj, create_using=nx.DiGraph)
    # nx.write_pajek(g, 'graph.pajek')
    # print([mod for id,mod in sorted(id2mod.items())])

    max_diff, eigen_values, embeddings = sdpclustering.get_embeddings(g, 40, 100, 0, None)
    hdb = HDBSCAN(min_cluster_size=5)
    hdb.fit(embeddings)
    # pos = nx.kamada_kawai_layout(g)
    pos = nx.nx_pydot.graphviz_layout(g, prog='sfdp', root=None)
    colors_list = list(mcd.XKCD_COLORS.values())
    c = [colors_list[i] for i in hdb.labels_]
    edge_colors = get_edge_colors(g, adj)
    nx.draw(g, pos=pos, arrows=True, node_color=c, edge_color=edge_colors, with_labels=True)
    plt.show()
    return embeddings


def create_cluster(adjacency_matrix: torch.Tensor, technique: str, k: int, path: str):
    if technique == 'spectral':
        return spectral_clustering(adjacency_matrix, k)
    elif technique == 'sdp':
        return sdp(adjacency_matrix, k)
    elif technique == 'infomap':
        return infomap(adjacency_matrix)
    elif technique=='kmeans':
        return pr_kmeans_clustering(adjacency_matrix, k, path)

