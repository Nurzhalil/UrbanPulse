import sys
sys.path.append('.')
import graf

G = graf.G

nodes_js = "const NODES = [\n"
for node_id, data in G.nodes(data=True):
    pos = data['pos']
    lat = -pos[1]
    lon = pos[0]
    nodes_js += f"  [{node_id}, {lat}, {lon}, 'Узел {node_id}'],\n"
nodes_js += "];"

edges_js = "const RAW_EDGES = [\n"
for u, v in G.edges():
    edges_js += f"  [{u}, {v}],\n"
edges_js += "];"

with open("graph_js.txt", "w", encoding="utf-8") as f:
    f.write(nodes_js + "\n\n" + edges_js)
print("done")
