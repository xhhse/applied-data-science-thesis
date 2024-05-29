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
import matplotlib.font_manager
from networkx.algorithms.community import greedy_modularity_communities
from networkx.algorithms.community import asyn_lpa_communities as lpa
import networkx.algorithms.community as nx_comm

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


def infomap_func(adjacency_matrix):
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


def experiment(adjacency_matrix, k):
    adj = get_adjmatrix(adjacency_matrix)
    g = nx.from_numpy_array(adj, create_using=nx.DiGraph)
    # nx.write_pajek(g, 'graph.pajek')
    # print([mod for id,mod in sorted(id2mod.items())])
    fig, axs = plt.subplots(1, 2)
    axs[0].imshow((adj + adj.T)/2) #, norm=matplotlib.colors.LogNorm())
    axs[1].imshow(adj) #, norm=matplotlib.colors.LogNorm())
    # plt.colorbar()
    plt.show()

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
        row[row < 1/196 ]= 0
    np.fill_diagonal(adj, 0)
    upper = np.triu(adj)
    lower = np.tril(adj)
    upper[upper>0] = 1
    lower[lower>0] = 1
    difference = upper - lower.T
    print(np.sum(difference, axis=None))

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

    # nx.write_pajek(g, 'graph.pajek')
    id2mod = {}
    for node in infomapWrapper.tree:
        if node.is_leaf:
            id2mod[node.node_id] = node.module_id

    for i in range(196):
        if i not in id2mod:
            id2mod[i] = -1

    with open('labels.csv', 'w') as f:
        f.write('node,label\n')
        for node, label in sorted(id2mod.items()):
            f.write(f'{node},{label}\n')

    max_diff, eigen_values, embeddings = sdpclustering.get_embeddings(g, 40, 100, 0, None)
    hdb = HDBSCAN(min_cluster_size=5)
    hdb.fit(embeddings)
    plt.clf()
    # pos = nx.kamada_kawai_layout(g)
    pos = nx.nx_pydot.graphviz_layout(g, prog='sfdp', root=None)
    colors_list = list(mcd.XKCD_COLORS.values())
    c = [colors_list[i] for i in hdb.labels_]
    edge_colors = get_edge_colors(g, adj)
    nx.draw(g, pos=pos, arrows=True, node_color=c, edge_color=edge_colors, with_labels=True)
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
    # print(edge_color_dict)
    # nx.set_edge_attributes(g, edge_color_dict)
    nx.draw(g, pos=pos, arrows=True, node_color=[colors_list[mod] for id,mod in sorted(id2mod.items())], edge_color=edge_colors, with_labels=True)
    # edge_labels=dict([((u,v,),round(d['weight'],2))
    #              for u,v,d in g.edges(data=True)])
    # nx.draw_networkx_edge_labels(g,pos,edge_labels=edge_labels)
    # plt.savefig('thegraph3.png', dpi=1200
    plt.show()
    # Convert to AGraph (DOT format)
    # agraph = nx.nx_agraph.to_agraph(g)
    # agraph.graph_attr.update(size='100,100')
    # agraph.graph_attr.update(overlap=False)
    # agraph.graph_attr.update(repulsiveforce=3)
    # agraph.graph_attr.update(K=4)
    # # Plot using Graphviz
    # agraph.draw('weighted_digraph.png', prog='sfdp')
    return embeddings


def sdp(adjacency_matrix, k):
    Q_value = []
    embeddingslist = []
    threshold_list = []
    k = []
    label = []
    crazy_thresholds = np.linspace(np.min(adjacency_matrix.numpy()), np.percentile(adjacency_matrix.numpy(), 80), 550)
    crazy_thresholds = crazy_thresholds[:-50]
    for h in crazy_thresholds: #range(1, 50):
        #adj = adjacency_matrix.detach().numpy().T
        adj = adjacency_matrix.detach().numpy().T.copy()
        threshold_value = h# / 1960
        threshold_list.append(threshold_value)
        for i, row in enumerate(adj):
            row[row <= threshold_value] = 0

        np.fill_diagonal(adj, 0)
        g = nx.from_numpy_array(adj, create_using=nx.DiGraph)
        max_diff, eigen_values, embeddings = sdpclustering.get_embeddings(g, 40, 100, 0, None)
        # print(embeddings)
        embeddingslist.append(embeddings)
        hdb = HDBSCAN(min_cluster_size=17)
        hdb.fit(embeddings)
        com_dict = dict()
        # print(hdb.labels_)
        for ila,la in enumerate(hdb.labels_):
            if la in com_dict:
                com_dict[la].append(ila)
            else:
                com_dict[la] = [ila]
        # com = hdb.labels_
        # print(com_dict.values())
        com = list(com_dict.values())

        label.append(com)
        k.append(len(com))
        # print(com)
        Q = nx.community.modularity(g, com)
        Q_value.append(Q)
    id_k = np.where(np.array(k) < 10)[0]
    max_Q = np.max([Q_value[i] for i in id_k])
    best_thres_id = int(np.where(Q_value == max_Q)[0][0])
    node_cluster = []
    label_list = np.zeros(196)+1000
    label_no = 0
    torch.save(label[best_thres_id], 'community.pth')
    for i in label[best_thres_id]:
        node_cluster.append(len(i))
        for j in i:
            label_list[j] = label_no
        label_no += 1
    thres = threshold_list[best_thres_id]
    best_thres = threshold_list[best_thres_id]
    best_embedding = np.asarray(embeddingslist[best_thres_id])

    color = np.zeros(196)
    for i, c in enumerate(label[best_thres_id]):
        for j in c:
            color[j] = i

    fig = plt.figure()
    # ax = fig.add_subplot(projection='3d')
    ax =fig.add_subplot()
    print(color)
    ax.scatter(best_embedding[:,0], best_embedding[:,1], c = color)# , best_embedding[:,2])
    plt.show()


    threshold_plot(threshold_list, Q_value, k, best_thres)
    adj = adjacency_matrix.detach().numpy().T
    for i, row in enumerate(adj):
        row[row <= thres] = 0

    np.fill_diagonal(adj, 0)
    G = nx.from_numpy_array(adj, create_using=nx.DiGraph)
    print('number of edges', len(G.edges))
    draw_spring(G, list(label[best_thres_id]))
    return thres, Q_value, label_list, node_cluster

def get_threshold_k(adjacency_matrix):
    adj = adjacency_matrix.detach().numpy().T
    attn_weight_list = np.sort(adj.flatten())
    #attn_weight_median = np.median(attn_weight_list)
    attn_weight_median = np.percentile(attn_weight_list, 60)
    weight_list = np.where(attn_weight_list>attn_weight_median)[0][0:500]
    print(len(weight_list))
    rows, cols = adj.shape[0], adj.shape[1]
    Q_value = []
    threshold_list = []
    k = []
    node_list = []
    im_label = []
    cluster_sizes = []
    with open('./merge_pdf/threshold_data.csv', 'w') as f:
        for idx in weight_list:
            thres = attn_weight_list[idx]
            for i, row in enumerate(adj):
                row[row < thres] = 0
            g = nx.DiGraph()
            for row in range(rows):
                for col in range(cols):
                    if (row != col):
                        g.add_edge(row, col, weight=adj[row, col])
            infomapWrapper = Infomap("--two-level --directed", silent=True, seed = 98, num_trials= 10, weight_threshold=thres)

            for u, v, a in g.edges(data=True):
                _ = infomapWrapper.addLink(u, v, a['weight'])

            infomapWrapper.run()

            id2mod = {}
            for node in infomapWrapper.tree:
                if node.is_leaf:
                    id2mod[node.node_id] = node.module_id
            overflow = 1000
            for i in range(196):
                if i not in id2mod:
                    id2mod[i] = overflow
                    overflow += 1
            labels = np.array([j for i, j in sorted(id2mod.items())])
            label = set(labels)
            label_dict = {}
            for key, value in id2mod.items():
                if value in label_dict.keys():
                    label_dict[value] |= {key}
                else:
                    label_dict[value] = {key}
            node_cluster = sorted([len(v) for k, v in label_dict.items()], reverse=True)
            communities = []
            for i in label:
                communities.append(set(np.where(labels == i)[0]))
            if len(communities)<196:
                Q = nx.community.modularity(g, communities)
                print('Q value', Q)
                print('number commuities', len(communities))
                Q_value.append(Q)
                threshold_list.append(thres)
                k.append(len(communities))
                node_list.append(node_cluster)
                im_label.append(id2mod)
                no_overflow = overflow-1000
                f.write('***************************************************\n')
                f.write(f'Modularity: {Q:.6f} | Threshold: {thres:.6f}\n'
                        f'No of cluster: {len(communities):.0f} | no of overflow: {no_overflow :.0f}\n')
                if no_overflow == 0:
                    f.write(f'Num of nodes in each cluster {node_cluster}\n')
                    cluster_sizes.append(node_cluster)
                else:
                    f.write(f'Num of nodes in each cluster {node_cluster[:-no_overflow]}\n')

                #raise RuntimeError("Oops! You code ran into an error!")
            #except Exception:
                #pass
            f.write('')
    print('k list', k)
    id = [i for i, e in enumerate(k) if e > 1][0] - 1
    Q_value = Q_value[id:]
    threshold_list = threshold_list[id:]
    k = k[id:]
    im_label = im_label[id:]
    node_list = node_list[id:]
    id_k = np.where(np.array(k) < 3)[0]
    print(k)
    print(Q_value)
    print(id_k)
    max_Q = np.max([Q_value[i] for i in id_k])
    print(max_Q)
    best_thres_id = int(np.where(Q_value == max_Q)[0][0])

    label_list = []
    for node, label in sorted(im_label[best_thres_id].items()):
         label_list.append(label)

    fig, ax1 = plt.subplots()
    plt.xlabel('Threshold')
    plt.plot(k, Q_value, 'o-', linewidth=2, markersize=3, color='tab:blue')
    # ax2 = ax1.twinx()
    # ax1.set_ylabel('Modularity', color='tab:blue')
    # ax1.plot(threshold_list, Q_value, 'o-', linewidth=2, markersize=3, color='tab:blue')
    # ax1.tick_params(axis='y', labelcolor='tab:blue')
    # ax2.set_ylabel('Number of clusters', color='red')
    # ax2.plot(threshold_list, k, 'o', color='red', markersize=3)
    # ax2.tick_params(axis='y', labelcolor='red')
    # ax2.axvline(x=threshold_list[best_thres_id], color='black', label='Best threshold')
    # ax2.legend()
    plt.savefig('./merge_pdf/threshold.pdf')
    plt.close(fig)
    return threshold_list[best_thres_id], Q_value[best_thres_id], label_list, node_list[best_thres_id]

def threshold_plot(threshold_list, Q_value, k, best_thres):
    fig, ax1 = plt.subplots()
    plt.xlabel('Threshold')
    ax2 = ax1.twinx()
    ax1.set_ylabel('Modularity', color='tab:blue')
    ax1.plot(threshold_list, Q_value, 'o-', linewidth=2, markersize=3, color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax2.set_ylabel('Number of clusters', color='red')
    ax2.plot(threshold_list, k, 'o', color='red', markersize=3)
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.axvline(x=best_thres, color='black', label='Best threshold')
    ax2.legend()
    plt.savefig('./result/threshold.png', dpi=600)
    plt.show()
    plt.close(fig)

def get_threshold(adjacency_matrix):
    Q_value = []
    threshold_list = []
    k = []
    node_list = []
    im_label = []
    com = []
    for h in range(1, 20):
        adj= adjacency_matrix.detach().numpy().T.copy()
        threshold_value = h / 196
        for i, row in enumerate(adj):
            row[row <= threshold_value] = 0

        np.fill_diagonal(adj, 0)
        g = nx.from_numpy_array(adj, create_using=nx.DiGraph)
        infomapWrapper = Infomap("--two-level --directed", silent=True, seed = 98)

        for u, v, a in g.edges(data=True):
            _ = infomapWrapper.addLink(u, v, a['weight'])

        infomapWrapper.run()

        id2mod = {}
        for node in infomapWrapper.tree:
            if node.is_leaf:
                id2mod[node.node_id] = node.module_id

        overflow = 1000
        for i in range(196):
            if i not in id2mod:
                id2mod[i] = overflow
                overflow += 1
        labels = np.array([j for i, j in sorted(id2mod.items())])
        label = set(labels)
        label_dict = {}
        for key, value in id2mod.items():
            if value in label_dict.keys():
                label_dict[value] |= {key}
            else:
                label_dict[value] = {key}
        node_cluster = sorted([len(v) for k, v in label_dict.items()], reverse=True)
        communities = []
        for i in label:
            communities.append(set(np.where(labels == i)[0]))
        try:
            com.append(communities)
            Q = nx.community.modularity(g, communities)
            Q_value.append(Q)
            threshold_list.append(threshold_value)
            k.append(len(communities))
            node_list.append(node_cluster)
            im_label.append(id2mod)
            no_overflow = overflow-1000
            if no_overflow == 0:
                cluster_sizes.append(node_cluster)

            raise RuntimeError("Oops! You code ran into an error!")
        except Exception:
            pass
    print(k)
    # id = [i for i, e in enumerate(k) if e > 1][0] - 1
    id = np.where(np.array(k) < 10)[0]
    max_Q = np.max([Q_value[i] for i in id])
    best_thres_id = int(np.where(Q_value == max_Q)[0][0])

    label_list = []

    for node, label in sorted(im_label[best_thres_id].items()):
         label_list.append(label)

    best_thres = threshold_list[best_thres_id]

    threshold_plot(threshold_list, Q_value, k, best_thres)
    torch.save(com[best_thres_id], 'community.pth')

    return threshold_list[best_thres_id], Q_value[best_thres_id], label_list, node_list[best_thres_id]

def infomap(adjacency_matrix):
    # adjacency_matrix = adjacency_matrix[1:, 1:]
    thres, Q_value, lable_list, node_list = get_threshold(adjacency_matrix)
    return thres, Q_value, lable_list, node_list

def draw_spring(G, com):
    pos = nx.spring_layout(G)
    NodeId = list(G.nodes())
    node_size = [G.degree(i) ** 1.2 * 90 for i in NodeId]
    plt.figure(figsize=(8, 6))
    nx.draw(G, pos, with_labels=True, node_size=node_size, node_color='w', node_shape='.')
    color_list = ['pink', 'orange', 'r', 'g', 'b', 'y', 'm', 'gray', 'black', 'c', 'brown']
    for i in range(len(com)):
        nx.draw_networkx_nodes(G, pos, nodelist=com[i], node_color=color_list[i])
    plt.show()

def louvain(adjacency_matrix):
    Q_value = []
    threshold_list = []
    k = []
    label = []
    for h in range(1, 50):
        #adj = adjacency_matrix.detach().numpy().T
        adj= adjacency_matrix.detach().numpy().T.copy()
        threshold_value = h / 1960
        threshold_list.append(threshold_value)
        for i, row in enumerate(adj):
            row[row <= threshold_value] = 0

        np.fill_diagonal(adj, 0)
        g = nx.from_numpy_array(adj, create_using=nx.DiGraph)

        com = nx_comm.louvain_communities(g, seed = 123)

        label.append(com)
        k.append(len(com))
        print(com)
        Q = nx.community.modularity(g, com)
        Q_value.append(Q)
    id_k = np.where(np.array(k) < 10)[0]
    max_Q = np.max([Q_value[i] for i in id_k])
    best_thres_id = int(np.where(Q_value == max_Q)[0][0])
    node_cluster = []
    label_list = np.zeros(196)+1000
    label_no = 0
    torch.save(label[best_thres_id], 'community.pth')
    for i in label[best_thres_id]:
        node_cluster.append(len(i))
        for j in i:
            label_list[j] = label_no
        label_no += 1
    thres = threshold_list[best_thres_id]
    best_thres = threshold_list[best_thres_id]

    threshold_plot(threshold_list, Q_value, k, best_thres)
    adj = adjacency_matrix.detach().numpy().T
    for i, row in enumerate(adj):
        row[row <= thres] = 0

    np.fill_diagonal(adj, 0)
    G = nx.from_numpy_array(adj, create_using=nx.DiGraph)
    print('number of edges', len(G.edges))
    draw_spring(G, list(label[best_thres_id]))
    return thres, Q_value, label_list, node_cluster

def label_propagation(adjacency_matrix):
    Q_value = []
    threshold_list = []
    k = []
    label = []
    for h in range(1, 50):
        adj = adjacency_matrix.detach().numpy().T
        threshold_value = h / 1960
        threshold_list.append(threshold_value)
        for i, row in enumerate(adj):
            row[row <= threshold_value] = 0

        np.fill_diagonal(adj, 0)
        g = nx.from_numpy_array(adj, create_using=nx.DiGraph)
        com = list(lpa(g))

        label.append(com)
        k.append(len(com))
        Q = nx.community.modularity(g, com)
        Q_value.append(Q)

    id_k = np.where(np.array(k) < 10)[0]
    max_Q = np.max([Q_value[i] for i in id_k])
    best_thres_id = int(np.where(Q_value == max_Q)[0][0])
    node_cluster = []
    label_list = np.zeros(196)+1000
    label_no = 0
    for i in label[best_thres_id]:
        node_cluster.append(len(i))
        for j in i:
            label_list[j] = label_no
        label_no += 1
    thres = threshold_list[best_thres_id]
    best_thres = threshold_list[best_thres_id]

    threshold_plot(threshold_list, Q_value, k, best_thres)
    adj = adjacency_matrix.detach().numpy().T
    for i, row in enumerate(adj):
        row[row <= thres] = 0

    np.fill_diagonal(adj, 0)
    G = nx.from_numpy_array(adj, create_using=nx.DiGraph)

    draw_spring(G, list(label[best_thres_id]))
    return thres, Q_value, label_list, node_cluster

def greedy_modularity(adjacency_matrix):
    Q_value = []
    threshold_list = []
    k = []
    label = []
    for h in range(1, 50):
        adj = adjacency_matrix.detach().numpy().T
        threshold_value = h / 196
        threshold_list.append(threshold_value)
        for i, row in enumerate(adj):
            row[row <= threshold_value] = 0

        np.fill_diagonal(adj, 0)
        g = nx.from_numpy_array(adj, create_using=nx.DiGraph)

        com = list(greedy_modularity_communities(g))

        label.append(com)
        k.append(len(com))
        Q = nx.community.modularity(g, com)
        Q_value.append(Q)

    id_k = np.where(np.array(k) < 10)[0]
    max_Q = np.max([Q_value[i] for i in id_k])
    best_thres_id = int(np.where(Q_value == max_Q)[0][0])
    node_cluster = []
    label_list = np.zeros(196)+1000
    label_no = 0
    for i in label[best_thres_id]:
        node_cluster.append(len(i))
        for j in i:
            label_list[j] = label_no
        label_no += 1
    thres = threshold_list[best_thres_id]
    best_thres = threshold_list[best_thres_id]

    threshold_plot(threshold_list, Q_value, k, best_thres)
    adj = adjacency_matrix.detach().numpy().T
    for i, row in enumerate(adj):
        row[row <= thres] = 0

    np.fill_diagonal(adj, 0)
    G = nx.from_numpy_array(adj, create_using=nx.DiGraph)

    draw_spring(G, list(label[best_thres_id]))
    return thres, Q_value, label_list, node_cluster



def create_cluster(adjacency_matrix: torch.Tensor, technique: str, k: int, path: str):
    if technique == 'spectral':
        return spectral_clustering(adjacency_matrix, k)
    elif technique == 'sdp':
        return sdp(adjacency_matrix, k)
    elif technique == 'infomap_func':
        return infomap_func(adjacency_matrix)
    elif technique == 'infomap':
        return infomap(adjacency_matrix)
    elif technique == 'louvain':
        return louvain(adjacency_matrix)
    elif technique == 'label_propagation':
        return label_propagation(adjacency_matrix)
    elif technique == 'greedy_modularity':
        return greedy_modularity(adjacency_matrix)
    elif technique=='kmeans':
        return pr_kmeans_clustering(adjacency_matrix, k, path)

