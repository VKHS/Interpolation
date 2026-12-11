# SYNTHETIC replica of the DIAL-Det tables job: the two archives of the pack stage

**Everything on this branch is synthetic.** These are the archives that stage 13 of `tables/dialdet_tables_arrhenius.sh` wrote for the synthetic replica described on the `main` branch. No image, detector or dataset annotation stands behind them, no number in them is a result of the paper, and nothing is fitted to the paper.

| File | Size |
|---|---|
| `SYNTHETIC_dialdet_tables_tables_manual_minimal.zip` | 2.4 MB |
| `SYNTHETIC_dialdet_tables_tables_manual_full.zip`, in 18 parts | 1.71 GB |

GitHub takes no file above 100 MB, so the full archive is cut into 18 parts of at most 95 MB, byte for byte. Join them and check all hashes:

```bash
git clone --depth 1 --branch synthetic-replica-archive https://github.com/VKHS/Interpolation.git SYNTHETIC_ARCHIVE
cd SYNTHETIC_ARCHIVE
cat SYNTHETIC_dialdet_tables_tables_manual_full.zip.part* > SYNTHETIC_dialdet_tables_tables_manual_full.zip
sha256sum -c SHA256SUMS
```

The same files, unpacked, with the inputs, the logs and a readable form of every checkpoint and evidence array, are on the branch `synthetic-replica-full`.
