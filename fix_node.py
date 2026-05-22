import os

with open("dashboard/index.html", "r", encoding="utf-8") as f:
    content = f.read()

# Replace hardcoded 86 with a dynamic central node
content = content.replace("zoomToNode(86, 2.8);", "let cNode = nodes.has(86) ? 86 : (NODES.length > 0 ? NODES[Math.floor(NODES.length/2)][0] : 1); zoomToNode(cNode, 2.8);")
content = content.replace("selectSensor(86);", "selectSensor(cNode);")

with open("dashboard/index.html", "w", encoding="utf-8") as f:
    f.write(content)

print("Updated 86 to cNode")
