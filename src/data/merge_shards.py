"""Concatenate document shards (SRC/*.npz) into a single uncompressed .npz.

python src/data/merge_shards.py lion_full/docs_top512 lion_full/docs_top512.npz
"""

import argparse
import glob

import scipy.sparse as sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="directory with shard .npz files")
    ap.add_argument("out", help="output .npz")
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.src}/*.npz"))
    D = sp.vstack([sp.load_npz(f) for f in files], format="csr")
    sp.save_npz(a.out, D, compressed=False)
    print(f"{len(files)} shards -> {D.shape}, {D.nnz / D.shape[0]:.0f} terms/doc", flush=True)


if __name__ == "__main__":
    main()
