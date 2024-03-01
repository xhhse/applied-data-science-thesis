#!/usr/bin/env python3

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import torch

def spectral_clustering(adjacency_matrix: torch.Tensor, k: int):
    pass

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
        closest_cluster[indices] = 0
        closest_cluster = np.nan_to_num(closest_cluster)
        new_index = rng.choice(all_possible_indices, size=1, p=closest_cluster/sum(closest_cluster))
        indices.append(new_index[0])
    return indices



def graph_kmeans(graph: nx.Graph, k: int) -> list[int]:
    distances = dict(nx.all_pairs_dijkstra_path_length(graph))
    clusters = get_start_clusters(graph, k)
    stable = 0
    trust = 20
    max_iter = 1000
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


def pr_kmeans_clustering(adjacency_matrix: torch.Tensor, k: int):
        g = nx.from_numpy_array(1/adjacency_matrix.detach().numpy())
        distances = dict(nx.all_pairs_dijkstra_path_length(g))
        clusters = graph_kmeans(g, k)
        assignment = get_closest_distance(g.nodes(), distances, clusters)
        colors = np.zeros(len(g.nodes))
        for i,c in enumerate(assignment):
            colors[i] = c
        pos = nx.kamada_kawai_layout(g, weight='weight')
        nx.draw(g, pos=pos, node_color=assignment, with_labels = True)
        # plt.savefig('graph_plot.png', dpi=600)
        plt.show()
        return assignment


def create_cluster(adjacency_matrix: torch.Tensor, technique: str, k: int):
    if technique == 'spectral':
        return spectral_clustering(adjacency_matrix, k)
    elif technique=='kmeans':
        return pr_kmeans_clustering(adjacency_matrix, k)

