import json

with open("notebooks/maritime_starter_notebook.ipynb") as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
for i, c in enumerate(nb['cells']):
    src = "".join(c['source']).strip().replace("\n", " ")
    print(f"Cell {i} [{c['cell_type']}]: {src[:120]}")
