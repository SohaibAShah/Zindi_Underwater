import json

with open("notebooks/Final_Solution_Walkthrough.ipynb") as f:
    nb = json.load(f)

for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    if cell.get("cell_type") == "markdown":
        print(f"MD [{i}]:", src[:150])
    elif "station" in src.lower() or "cluster" in src.lower() or "station" in src.lower():
        print(f"CODE [{i}]:", src[:200])
