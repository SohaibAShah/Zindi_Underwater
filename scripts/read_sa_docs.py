import zipfile

with zipfile.ZipFile("data/raw/South_African_Real_Acoustics.zip") as z:
    for name in ["README.md", "DATA_DICTIONARY.md", "stations.csv", "recorders.csv"]:
        print(f"\n==================== {name} ====================")
        print(z.read(name).decode("utf-8")[:2000])
