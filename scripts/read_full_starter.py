import json

with open("notebooks/maritime_starter_notebook.ipynb") as f:
    nb = json.load(f)

for i, cell in enumerate(nb["cells"]):
    print(f"\n--- CELL {i} ({cell.get('cell_type')}) ---")
    src = "".join(cell.get("source", []))
    print(src)
