import networkx as nx
from networkx.generators.community import LFR_benchmark_graph
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from SDPclustering import get_embeddings
from sklearn.cluster import SpectralClustering
from sklearn.cluster import KMeans, DBSCAN
import numpy as np

n = 250
tau1 = 3
tau2 = 1.5
mu = 0.05
G = LFR_benchmark_graph(
    n, tau1, tau2, mu, average_degree=5, min_community=20, seed=10, max_iters=1000
)
communities = {frozenset(G.nodes[v]["community"]) for v in G}
communities = list(communities)
file_content = ''
for i,j in G.edges():
    file_content += f'{i} {j}\n'
with open('graphs/lfr.txt', 'w') as f:
    f.write(file_content)
with open('graphs/lfr_communities.txt', 'w') as f:
    f.write(f'{communities}')


dim, val, embeddings = get_embeddings(G, 20, 10000, 0, None)
k = len(communities)
print(k)
correct = 0
# print(embeddings)
kmeans = KMeans(n_clusters=k, random_state=0, n_init="auto").fit(embeddings)
db = DBSCAN(eps=0.15, min_samples=2).fit(embeddings)
sc = SpectralClustering(k, affinity='precomputed', n_init=100,
                         assign_labels='discretize')
sc.fit_predict(nx.to_numpy_array(G))
sc_predict = 0
for i in range(n):
    predicted = kmeans.labels_[i]
    predicted2 = sc.labels_[i]
    if i in communities[predicted]:
        correct += 1
    if i in communities[predicted2]:
        sc_predict += 1

print(correct/n)
print(sc_predict/n)
markers = 'so^>v<dph8'
clss = list(mcolors.XKCD_COLORS)# ['red', 'blue', 'green', 'yellow', 'purple', 'lightblue', 'orange', 'pink']
shapes = {}
pos = nx.kamada_kawai_layout(G)
for i, v in enumerate(embeddings):
    pos[i] = np.array([v[0],v[1]])
for i,c in enumerate(communities):
        colors = list()
        for j in c:
            colors.append(clss[db.labels_[j]])
        print(colors)
        nx.draw(G, pos=pos, node_shape=markers[i], nodelist = c, node_color=colors)
    # for n in c:
        # shapes[n] = markers[i]

print(shapes)
print(kmeans.labels_)
# nx.draw(G,pos=pos, node_color=kmeans.labels_)
plt.savefig('vrazy.svg', dpi=1000)
plt.show()



# nx.draw(G)
# plt.show()
