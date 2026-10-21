import json

with open("notebooks/maritime_starter_notebook.ipynb") as f:
    nb = json.load(f)
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    if "score_added_vessel" in src or "share_added_vessel" in src:
        print(f"=== CELL {i} ({cell.get('cell_type')}) ===")
        print(src)
