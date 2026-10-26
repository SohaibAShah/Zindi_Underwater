import zipfile
from pathlib import Path

zip_path = Path("data/raw/South_African_Real_Acoustics.zip")
if not zip_path.exists():
    print("Zip not found!")
else:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        print(f"Total files in zip: {len(names)}")
        print("Sample files:")
        for n in names[:25]:
            info = z.getinfo(n)
            print(f"  {n:50s} ({info.file_size / 1024 / 1024:.2f} MB)")
