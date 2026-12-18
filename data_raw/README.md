# Raw data (not included)

Download the three cohorts into this folder with the layout below. `SHA256SUMS.txt` lists the checksums of the
files used for the paper (it also lists files of two earlier pilot datasets that the battery protocol does not use).

| Path | Source |
|---|---|
| `battery/2017-05-12_batchdata_updated_struct_errorcorrect.mat` | Severson et al. (2019), batch 1, https://data.matr.io/1/projects/5c48dd2bc625d700019f3204 |
| `battery/2017-06-30_batchdata_updated_struct_errorcorrect.mat` | Severson et al. (2019), batch 2, same page |
| `battery/2018-04-12_batchdata_updated_struct_errorcorrect.mat` | Severson et al. (2019), batch 3, same page |
| `zhu/Dataset_1_NCA_battery.zip`, `zhu/Dataset_2_NCM_battery.zip`, `zhu/Dataset_3_NCM_NCA_battery.zip` | Zhu et al. (2022), https://doi.org/10.5281/zenodo.6405084 |
| `ma/our_data.zip` | Ma et al. (2022), https://doi.org/10.17632/nsc7hnsg4s.2 |

Then extract the archives:

```bash
cd data_raw
for z in zhu/Dataset_*.zip; do unzip -q "$z" -d zhu/extracted; done   # -> zhu/extracted/Dataset_1_NCA_battery/*.csv ...
unzip -q ma/our_data.zip -d ma/extracted                              # -> ma/extracted/our_data/*.pkl
```

The Ma et al. files are Python pickles. `gates/battery/safe_pickle.py` loads them with an allow-list unpickler
that accepts only numpy and pandas data containers, so a modified file cannot run code.
