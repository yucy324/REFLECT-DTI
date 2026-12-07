# Data preparation

For one-command preparation, use the download links and setup command in [README.md](README.md). The sections below document the same workflow step by step.

This repository does not redistribute dataset CSVs. Obtain the source files separately under their respective terms. DrugBank-derived data are not included; consult the [DrugBank 5.1.5 release and terms](https://go.drugbank.com/releases/5-1-5). The [TriDTI paper](https://doi.org/10.1093/bib/bbag034) credits [HyperAttentionDTI](https://doi.org/10.1093/bioinformatics/btab715) for its DrugBank benchmark.

## BioSNAP, BindingDB and Human

Use the `biosnap/random`, `bindingdb/random` or `human/random` directory from the [pinned ESP-DTI snapshot](https://github.com/qianwindfeng/ESP-DTI/tree/a8f7e2129a4085da7c977504e766d75a39ef04c1). Example:

```bash
python prepare_data.py --dataset biosnap --source path/to/ESP-DTI/biosnap/random --output data/biosnap
```

For BindingDB or Human, replace `biosnap` in all three places. BioSNAP and Human retain the source test pairs after normalization and deduplication; BindingDB is deduplicated and re-split.

## Davis and DrugBank

Use the `dataset/DAVIS_5fold/fold0` or `dataset/DrugBank_5fold/fold0` directory from the [pinned TriDTI snapshot](https://github.com/knhc1234/TriDTI/tree/613d41d410d2d52e40dcfff92073787b64a5b6b5). Example:

```bash
python convert_fold_data.py --source path/to/TriDTI/dataset/DAVIS_5fold/fold0 --output intermediate/davis
python prepare_data.py --dataset davis --source intermediate/davis --output data/davis
```

For DrugBank, use its fold-0 directory and replace `davis` with `drugbank`. The converter canonicalizes identities, removes conflicting pairs and makes a stratified intermediate split. The second step retains the intermediate test set. These are not the original TriDTI test splits.
