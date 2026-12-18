# Downscaling Landsat to Sentinel-2 with Direct Sampling

Landsat 30 m images are downscaled to 10 m with a log-linear regression and
Direct Sampling (`gs.mps`) of its residual, trained on the neighbouring tile.
The results are compared with the regression and with a pre-trained RDN.

## Files

- `data.py`: reads one scene of the Land2Sent data.
- `method.py`: the regression and the downscaling of one window.
- `run.py`: downscales the 16 windows of each scene, three realizations each.
- `rdn.py`: the pre-trained RDN in numpy, without PyTorch.
- `evaluate.py`: the scores table.
- `figures.py`: the workflow, results and scenes figures.
- `lists/tiles.json`: the five scenes, their target and training tiles.

## Data

The Land2Sent benchmark and the RDN weights of Wang et al. (2026) are not
part of this folder. Extract the five target tiles (test split) and the five
training tiles (train split, float32) as

```
land2sent/test/{Landsat,Sentinel}_float32/<pre>_<target>.tif
land2sent/train_sel/{Landsat,Sentinel}_float32/<pre>_<ti>.tif
```

with the names in `lists/tiles.json`. The RDN weights are
`LDS2STN_ckpt3/RDN_BIX3/RDN_epoch_99.pth` of the published weights.

## Run

```bash
python run.py --data land2sent --workers 4
python rdn.py --data land2sent --weights RDN_epoch_99.pth
python evaluate.py --data land2sent
python figures.py --data land2sent
```

`figures.py` reads `results/scores.json`, so `evaluate.py` runs first.

## Runtime

The 240 windows (5 scenes, 16 windows, 3 members) are independent, so we
recommend running `run.py` on a cluster with many workers. It skips windows whose file exists, so it can
be stopped and restarted.

## Outputs

- `out/img<k>/s<s>_w<j>.npz`: realization `s` of window `j` of scene `k`.
- `out/rdn_img<k>.npy`: the RDN result of scene `k`.
- `results/scores.md` and `.json`: the scores table and the numbers of the results figure.
- `results/fig*.pdf` and `.png`: the figures.
