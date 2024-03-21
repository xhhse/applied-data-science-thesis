#+!/usr/bin/env python3
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
import networkx as nx
from typing import Optional


conv_tolerance = 1e-4
eigensystem_tolerance = 1e-10


@dataclass
class Node:
    id: int
    deg: int
    neigh: list[int]
    s: list[float]


@dataclass
class Graph:
    num_nodes: int
    num_edges: int
    perm: list[int]
    nodes: list[Node]


def read_nxgraph(G: nx.Graph) -> Graph:
    print(G)
    integer_graph = nx.convert_node_labels_to_integers(G)
    nodes = list()
    for n in integer_graph.nodes():
        neigh = list(integer_graph.neighbors(n))
        nodes.insert(n, Node(n, len(neigh), neigh, list()))

    g = Graph(integer_graph.number_of_nodes(), integer_graph.number_of_edges(), list(), nodes)
    return g


def from_networkx(
        G: nx.Graph,
        m: int,
        max_iter: int,
        random_seed: int,
        gamma: Optional[float]) -> tuple[int, float, np.ndarray, np.ndarray]:
    g = read_nxgraph(G)
    return from_graph(g, m, max_iter, random_seed, gamma)


def from_graph(
        g: Graph,
        m: int,
        max_iter: int,
        random_seed: int,
        gamma: Optional[float]) -> tuple[int, float, np.ndarray, np.ndarray]:
    num_with_edges = 0
    for i in range(g.num_nodes):
        if g.nodes[i].deg > 0:
            num_with_edges += 1
    assert num_with_edges > 0, 'No nodes with edges detected'
    if gamma is None:
        gamma = 2 * g.num_edges / num_with_edges / num_with_edges
    rng = np.random.default_rng(random_seed)
    total_mag = np.zeros(m, np.float64)
    local_field = np.zeros(m, np.float64)
    init_spin(g, m, rng)
    max_diff = np.inf
    for t in range(max_iter):
        max_diff = one_step(g, m, gamma, rng, total_mag, local_field)
        if max_diff < conv_tolerance:
            break
    num_proj, val, vec = compute_projections(g, m, rng)
    return num_proj, max_diff, val, vec


def get_embeddings(
        G: nx.Graph,
        m: int,
        max_iter: int,
        random_seed: int,
        gamma: Optional[float]) -> tuple[float, np.ndarray, list[np.ndarray]]:
    g = read_nxgraph(G)
    num_proj, max_diff, val, vec = from_graph(g, m, max_iter, random_seed,gamma)
    return max_diff, val[:num_proj], [(vec @ np.asarray(g.nodes[i].s))[:num_proj] for i in range(g.num_nodes)]


def read_graph(path: str) -> Graph:
    num_times_node_read = defaultdict(int)
    neighbors = defaultdict(set)
    num_edges = 0
    with open(path, 'r') as f:
        for line in f.readlines():
            line = line.strip()
            nodes = line.split(' ')
            assert len(nodes) == 2, 'Wrong number of nodes'
            for n in nodes:
                num_times_node_read[int(n)] += 1
            n1, n2 = nodes
            neighbors[int(n1)].add(int(n2))
            neighbors[int(n2)].add(int(n1))
            num_edges += 1
    num_nodes = len(num_times_node_read.items())
    nodes = list()
    for n, occ in sorted(num_times_node_read.items()):
        nodes.insert(n, Node(n, len(neighbors[n]), list(neighbors[n]), list()))

    g = Graph(num_nodes, num_edges, list(), nodes)
    return g


def init_spin(g: Graph, m: int, rng: np.random.Generator):
    for n in g.nodes:
        if n.deg > 0:
            for j in range(m):
                n.s.append(1 if rng.random() < 0.5 else -1)
            tmp = float(1.0/np.linalg.norm(n.s))
            for j in range(m):
                n.s[j] *= tmp
        else:
            for j in range(m):
                n.s.append(0.0)


def one_step(g: Graph, m: int, gamma: float, rng: np.random.Generator,total_mag: np.ndarray, local_field: np.ndarray):

    g.perm = list(range(g.num_nodes))
    for j in range(m):
        total_mag[j] = 0.0
    num = g.num_nodes
    for i in range(g.num_nodes):
        for j in range(m):
            total_mag[j] += g.nodes[i].s[j]

    max_diff = 0
    while num > 0:
        chosen_index = rng.integers(num)
        chosen_node = g.nodes[g.perm[chosen_index]]
        g.perm[chosen_index] = g.perm[num - 1]
        num -= 1
        if chosen_node.deg > 0:
            for j in range(m):
                local_field[j] = -gamma * total_mag[j]
            for k in range(chosen_node.deg):
                for j in range(m):
                    local_field[j] += g.nodes[chosen_node.neigh[k]].s[j]
            tmp = np.linalg.norm(local_field)
            if tmp != 0.0:
                tmp = 1.0/tmp
                diff = 0.0
                for j in range(m):
                    new = tmp * local_field[j]
                    diff += (new-chosen_node.s[j])**2
                    total_mag[j] += new - chosen_node.s[j]
                    chosen_node.s[j] = new
                if diff > max_diff:
                    max_diff = diff
    return max_diff


def print_embeddings(num_proj: int, val: np.ndarray, m: int, vec: np.ndarray, g: Graph):
    print(f'\n\n# Eigenvalues of the empirical covariance:{val[:num_proj]}\n#')
    print(f'# node_index, degree,, projections along the first {num_proj} eigenvectors')
    for i in range(g.num_nodes):
        if g.nodes[i].deg > 0:
            print(f'{i} {g.nodes[i].deg} {[(vec @ np.asarray(g.nodes[i].s))[:num_proj] for i in range(g.num_nodes)]}')
        else:
            print(f'{i} 0')


def compute_projections(g: Graph, m: int, rng: np.random.Generator):
    val = np.zeros(m)
    new = np.zeros(m)
    cov = np.zeros((m, m))
    vec = np.zeros((m, m))

    num = 0
    for i in range(g.num_nodes):
        if g.nodes[i].deg > 0:
            num += 1
            for j in range(m):
                for k in range(m):
                    cov[j][k] += g.nodes[i].s[j] * g.nodes[i].s[k]
    for j in range(m):
        for k in range(m):
            cov[j][k] /= num

    i = 0
    sum_val = 0.0
    m_sqrt = np.sqrt(m)
    while i < m and sum_val < 0.999999:
        for j in range(m):
            vec[i][j] = (1.0 if rng.random() < 0.5 else -1.0)/m_sqrt
        while True:
            for j in range(m):
                new[j] = np.dot(cov[j], vec[i])
            for k in range(i):
                tmp = np.dot(new, vec[k])
                for j in range(m):
                    new[j] -= tmp * vec[k][j]
            val[i] = np.dot(new, vec[i])
            tmp = 1.0 / np.linalg.norm(new)
            dist = 0.0
            for j in range(m):
                new[j] *= tmp
                dist += (new[j] - vec[i][j]) **2
                vec[i][j] = new[j]
            if dist <= eigensystem_tolerance:
                break
        sum_val += val[i]
        i += 1
    num_proj = i
    return num_proj, val, vec


def main(path, m, max_iter, random_seed, gamma):
    path = 'g.txt'
    print(f'# reading graph file {path}...', end='')
    g = read_graph(path)
    print('done')
    num_with_edges = 0
    for i in range(g.num_nodes):
        if g.nodes[i].deg > 0:
            num_with_edges += 1
    assert num_with_edges > 0, 'No nodes with edges detected'
    if gamma == None:
        gamma = 2 * g.num_edges / num_with_edges / num_with_edges
    else:
        gamma = float(gamma)

    print(f'# running SDP clustering on data in file {path}')
    print(f'# num nodes = {num_with_edges}  num edges = {g.num_edges}')
    print(f'# m = {m}  max_iter = {max_iter}  gamma = {gamma}, random_seed {random_seed}')
    print(f'# Convergence tolerance = {conv_tolerance} Eigensytem tolerance = {eigensystem_tolerance}')

    rng = np.random.default_rng(random_seed)
    total_mag = np.zeros(m, np.float64)
    local_field = np.zeros(m, np.float64)
    init_spin(g, m, rng)
    print('#\n# time, max_diff')
    for t in range(max_iter):
        max_diff = one_step(g, m, gamma, rng, total_mag, local_field)
        print(f'{t+1} {max_diff}')
        if max_diff < conv_tolerance:
            break
    num_proj, val, vec = compute_projections(g, m, rng)
    print_embeddings(num_proj, val, m, vec, g)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('graphFile', type=str, help='Graph file to read')
    parser.add_argument('m', type=int)
    parser.add_argument('max_iter', type=int)
    parser.add_argument('random_seed', type=int)
    parser.add_argument('gamma', nargs='?', default=None)
    args = parser.parse_args()
    main(args.graphFile, args.m, args.max_iter, args.random_seed, args.gamma)
