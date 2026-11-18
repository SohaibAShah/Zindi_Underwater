import zipfile, io
import pyarrow.parquet as pq

with zipfile.ZipFile('data/raw/South_African_Real_Acoustics.zip') as z:
    parquets = [n for n in z.namelist() if n.endswith('.parquet')]
    for p in parquets[:2]:
        t = pq.read_table(io.BytesIO(z.read(p)), columns=['TOL_31.6'])
        vals = t['TOL_31.6'].slice(0, 5).to_pylist()
        print(p, vals)
