#!/usr/bin/env python3

import networkx as nx
from graphkmeans import GraphKMeans
from  plt_util import graph_parition_plot
import matplotlib.pyplot as plt
import numpy as np

def spectral_clustering(adjacency_matrix, k):
    pass

def get_closest_distance(nodes, distances: dict[int, int], indices: list[int]):
    print(type(nodes))
    best_distances = np.ones(len(nodes))
    best_distances_index = np.zeros(len(nodes))
    best_distances *= np.inf
    for n in nodes:
        current_best = best_distances[n]
        for i in indices:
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
    for i in range(100):
        new_partition = get_closest_distance(graph.nodes, distances, clusters)
        new_clusters = list()
        for c in clusters:
            nodes_in_cluster = np.where(new_partition == c)[0]
            sub_g = graph.subgraph(nodes_in_cluster)
            page_rank = nx.pagerank(sub_g,weight='weight')
            cluster_center = max(page_rank, key=page_rank.get)
            new_clusters.append(cluster_center)
        if sorted(clusters) == sorted(new_clusters):
            break
        clusters = new_clusters
    return clusters

def create_cluster(adjacency_matrix, technique: str, k: int):
    if technique == 'spectral':
        return spectral_clustering(adjacency_matrix, k)
    else:
        # print(adjacency_matrix.detach().numpy())
        g = nx.from_numpy_array(1/adjacency_matrix.detach().numpy())
        clusters = graph_kmeans(g, k)
        print(clusters)
        colors = np.zeros(len(g.nodes))
        for c,i in enumerate(clusters):
            colors[c] = i
        pos = nx.kamada_kawai_layout(g, weight='weight')
        nx.draw(g, pos=pos, node_color=colors, with_labels = True)
        plt.show()
        g_kmeans = GraphKMeans(g,k, n_iter=100, centrality_method='page_rank')
        d = g_kmeans.fit()
        draw = graph_parition_plot(g,d)
        draw.draw_graph_partition()

