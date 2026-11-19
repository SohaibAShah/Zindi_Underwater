import numpy as np

d = np.load('data/processed/synth/synth_s2.npz')
print('Keys:', list(d.keys()))
for k in d.keys():
    print(k, d[k].shape, d[k].dtype)
