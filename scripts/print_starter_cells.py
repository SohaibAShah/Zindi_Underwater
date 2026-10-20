import json

with open("notebooks/maritime_starter_notebook.ipynb") as f:
    nb = json.load(f)

for i in [9, 10, 11]:
    print(f"--- Cell {i} [{nb['cells'][i]['cell_type']}] ---")
    print("".join(nb['cells'][i]['source']))
