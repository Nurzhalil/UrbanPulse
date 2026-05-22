import os

with open("dashboard/index.html", "r", encoding="utf-8") as f:
    lines = f.readlines()

with open("graph_js.txt", "r", encoding="utf-8") as f:
    graph_js = f.read()

start_idx = 254 # 0-indexed line 255
end_idx = 350 # 0-indexed line 351

new_lines = lines[:start_idx] + [graph_js + "\n\n"] + lines[end_idx:]

with open("dashboard/index.html", "w", encoding="utf-8") as f:
    f.writelines(new_lines)

print("Replaced lines 255-350 with graph_js.txt")
