import matplotlib as plt
import networkx as nx
from SDPclustering import get_embeddings
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN, SpectralClustering

G = nx.read_gml('graphs/netscience.gml')
Gcc = sorted(nx.connected_components(G), key=len, reverse=True)
G = G.subgraph(Gcc[0])
G = nx.convert_node_labels_to_integers(G)
# colors = []
# for n in G.nodes():
#     pol = G.nodes[n]['value']
#     if pol == 'l':
#         colors.append('blue')
#     elif pol == 'c':
#         colors.append('red')
#     else:
#         colors.append('purple')
print(G)
dif, val, vec = get_embeddings(G, 40, 10000, 0, None)
plt.show()
db = DBSCAN(eps=0.15, min_samples=2).fit(vec)
# plt.scatter([x[0] for x in vec], [x[1] for x in vec], c=colors)
pos = {}
for i, v in enumerate(vec):
    pos[i] = np.array([v[0],v[1]])
# nx.draw(G, pos = pos, node_color=colors)
spc = SpectralClustering(n_clusters = 5, affinity='precomputed')
spc.fit(nx.to_numpy_array(G))
nx.draw(G, node_color=spc.labels_)#, node_color=colors)
plt.show()


