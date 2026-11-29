"""Diagnostic: do the on-disk offload group files hold the model's weights?

Group files name their tensors tensor_0.., so tensors are matched by a
fingerprint: shape plus the sum and the absolute sum of the values (as
float64, after a cast to float32, since a group file may hold a tensor in a
wider type than the checkpoint). Reports checkpoint tensors with no match in
the group files, and group tensors with no match in the checkpoint.

usage: verify_offload.py COMPONENT_DIR GROUP_DIR
"""
import collections
import glob
import os
import sys

import torch
from safetensors import safe_open


def fingerprints(folder):
    out = collections.Counter()
    names = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                t = s.get_tensor(k).to(torch.float32).double()
                fp = (tuple(t.shape), round(float(t.sum()), 3), round(float(t.abs().sum()), 3))
                out[fp] += 1
                names.setdefault(fp, f"{os.path.basename(f)}:{k}")
    return out, names


src, src_names = fingerprints(sys.argv[1])
grp, grp_names = fingerprints(sys.argv[2])
missing = src - grp
extra = grp - src
print(f"checkpoint tensors {sum(src.values())}, group tensors {sum(grp.values())}")
print(f"checkpoint tensors with no match on disk: {sum(missing.values())}")
for fp in list(missing)[:20]:
    print("  MISSING", src_names[fp], fp)
print(f"group tensors with no match in the checkpoint: {sum(extra.values())}")
for fp in list(extra)[:20]:
    print("  EXTRA  ", grp_names[fp], fp)
