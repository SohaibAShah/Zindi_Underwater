**External data declaration: VTUAD (rebuilt) v1.3.2 and HearMyShip v1.0.0**

1. **VTUAD: An AIS-Auto-Labeled Vessel-Type Underwater Acoustic Dataset Reconstructed from Ocean Networks Canada Archives**, v1.3.2. Authors: Hao Yuan, Wenbo Wang, Tian Li, Guici Chen, Lingjiang Zeng and Sixian Liu.
   - Source: https://doi.org/10.5281/zenodo.23037895. Licence: CC BY 4.0. Upstream data: Ocean Networks Canada, Oceans 3.0, https://doi.org/10.17616/R3RW43.
   - Files: `vtuad_strict_wav_vessel.zip.part01–03` and `vtuad_strict_wav_background.zip`, verified against `strict_interval_wav_SHA256SUMS.txt`, plus `registry_anonymized.csv`. Free download, no account.
   - Preprocessing: the starter notebook's `minute_band_power` method (2 s Hann periodograms over the 25 deci-decade bands), at 10 s resolution before re-timing to minutes. Absolute gain is discarded.
   - Use: vessel clips are the counted passage component in our own synthetic training mixtures with the released South African backgrounds. Background-class clips are added only as uncounted ambient sound. Hulls are split between training and validation.
2. **HearMyShip: A Database of Underwater Radiated Noise from Small Vessels in the Coastal Area**, v1.0.0. Authors: Shipton, Obradović, Ferreira, Mišković, Bulat, Cukrov and Diamant.
   - Source: https://doi.org/10.57760/sciencedb.13099 (CC0 1.0).
   - File: the per-vessel third-octave table `vessels.json` from https://hearmyship.fer.hr/api/vessels-download (SHA-256 `460bcb34ca05e8a4f680218a51cdf87201871f49aef221851e50982496a5948b`). No audio. Free, no account.
   - Use: third-octave source spectra, turned into synthetic straight-line passes (random closest-approach distance, recorded speed, spherical spreading). They are added to training backgrounds only as natural vessel sound that never counts toward the target.

Test.csv is used for inference only. Every generator setting is fixed a priori from the challenge documentation and these sources, and every model choice is made on our own held-out validation (held-out stations and hulls). No audio or challenge data is redistributed.
