r"""
Residual dense network
----------------------

Forward pass of the pre-trained RDN (Zhang et al. 2018, scale 3, 20 residual
dense blocks) in numpy, without PyTorch, for the comparison with the Land2Sent
weights of Wang et al. (2026). The checkpoint is read with a restricted
unpickler that only accepts tensor storage and an ordered dict.

    python rdn.py --data land2sent --weights RDN_epoch_99.pth
"""

import argparse
import collections
import os
import pickle
import zipfile

import data
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

###############################################################################
# Checkpoint: the tensors of a .pth state dict as numpy arrays.

DTYPE = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "DoubleStorage": np.float64,
}


def load_checkpoint(path):
    """Dict of name -> numpy array of a .pth file; any other global is refused."""
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]

    def rebuild(storage, offset, size, stride, *args):
        base = storage[offset:]
        if not size or not np.prod(size):
            return np.zeros(size, base.dtype)
        strides = [s * base.itemsize for s in stride]
        return np.lib.stride_tricks.as_strided(
            base, shape=size, strides=strides
        ).copy()

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return rebuild
            if (module, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if module == "torch" and name in DTYPE:
                return DTYPE[name]
            raise pickle.UnpicklingError(f"blocked {module}.{name}")

        def persistent_load(self, pid):
            _, dtype, key, _, _ = pid
            return np.frombuffer(z.read(f"{root}/data/{key}"), dtype=dtype)

    with z:
        return Unpickler(z.open(f"{root}/data.pkl")).load()


###############################################################################
# Layers: zero-padded convolution and pixel shuffle.


def conv(x, w, b):
    """Convolution of x (Cin, H, W) with w (Cout, Cin, k, k), zero padding, stride 1."""
    k = w.shape[-1]
    p = k // 2
    _, H, W = x.shape
    xp = np.pad(x, ((0, 0), (p, p), (p, p))) if p else x
    out = np.empty((w.shape[0], H * W), np.float32)
    out[:] = b[:, None]
    for dy in range(k):
        for dx in range(k):
            patch = np.ascontiguousarray(xp[:, dy : dy + H, dx : dx + W])
            out += w[:, :, dy, dx] @ patch.reshape(x.shape[0], -1)
    return out.reshape(-1, H, W)


def pixel_shuffle(x, r):
    """Pixel shuffle of x (C r^2, H, W) to (C, H r, W r), the layout of torch.nn.PixelShuffle."""
    c, H, W = x.shape
    c //= r * r
    return (
        x.reshape(c, r, r, H, W)
        .transpose(0, 3, 1, 4, 2)
        .reshape(c, H * r, W * r)
    )


###############################################################################
# Network: shallow features, residual dense blocks, global fusion, upsampling.


def rdn(weights, x):
    """Super-resolution by 3 of x (4, H, W) float32 with the weights of a checkpoint."""

    def layer(name):
        return weights[name + ".weight"], weights[name + ".bias"]

    f1 = conv(x, *layer("SFENet1"))
    h = conv(f1, *layer("SFENet2"))
    outs = []
    n_blocks = len({k.split(".")[1] for k in weights if k.startswith("RDBs.")})
    for d in range(n_blocks):
        prefix = f"RDBs.{d}.convs."
        n_conv = len(
            {k.split(".")[3] for k in weights if k.startswith(prefix)}
        )
        y = h
        for c in range(n_conv):
            z = conv(y, *layer(f"{prefix}{c}.conv.0"))
            y = np.concatenate([y, np.maximum(z, 0)], 0)
        h = conv(y, *layer(f"RDBs.{d}.LFF")) + h
        outs.append(h)
    g = conv(np.concatenate(outs, 0), *layer("GFF.0"))
    g = conv(g, *layer("GFF.1")) + f1
    return conv(
        pixel_shuffle(conv(g, *layer("UPNet.0")), 3), *layer("UPNet.2")
    )


###############################################################################
# Prediction of the five test tiles.


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data", default=data.DATA_DIR)
    ap.add_argument("--weights", required=True)
    args = ap.parse_args()
    weights = load_checkpoint(args.weights)
    os.makedirs(OUT, exist_ok=True)
    for k in sorted(data.scenes()):
        tg_ls = data.load(k, args.data)[1].astype(np.float32)
        np.save(os.path.join(OUT, f"rdn_img{k}.npy"), rdn(weights, tg_ls))
        print(f"scene {k} done", flush=True)


if __name__ == "__main__":
    main()
