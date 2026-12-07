# REFLECT-DTI

PyTorch implementation for ''Relational Feedback Learning with Graph-Informed Residual Rectification for Drug--Target Interaction Prediction.''

## Install

Use Python 3.12 and a PyTorch 2.6 build compatible with your device.

```bash
python -m pip install -r requirements.txt
```

## Download and prepare data

- [BioSNAP](https://github.com/qianwindfeng/ESP-DTI/tree/a8f7e2129a4085da7c977504e766d75a39ef04c1/biosnap/random)
- [BindingDB](https://github.com/qianwindfeng/ESP-DTI/tree/a8f7e2129a4085da7c977504e766d75a39ef04c1/bindingdb/random)
- [Human](https://github.com/qianwindfeng/ESP-DTI/tree/a8f7e2129a4085da7c977504e766d75a39ef04c1/human/random)
- [Davis](https://github.com/knhc1234/TriDTI/tree/613d41d410d2d52e40dcfff92073787b64a5b6b5/dataset/DAVIS_5fold/fold0)
- [DrugBank](https://github.com/knhc1234/TriDTI/tree/613d41d410d2d52e40dcfff92073787b64a5b6b5/dataset/DrugBank_5fold/fold0)

```bash
python prepare_data.py --dataset biosnap --source "path/to/extracted/dataset"
```

Use the downloaded dataset folder as `--source`. Prepared files are written to `data/<dataset>`.

## Train and evaluate

```bash
python train.py --dataset biosnap --data-root data/biosnap --feature-cache cache/biosnap --output runs/biosnap --device cuda:0
```

Set `--device cpu` to run on CPU. The first run downloads the ESM-2 weights if needed.

The output folder contains `history.json` (training loss and validation metrics), `best_val.pt` (the checkpoint with the highest validation AUROC), and `test.json` (test AUROC, AP, and F1).
