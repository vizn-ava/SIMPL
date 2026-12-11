import torch, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

X = np.load(ROOT / "outputs" / "T_global_X_L64.npy")
print(f"X_raw shape: {X.shape}")
print(f"  N={X.shape[0]} segments, L={X.shape[1]} events/seg, d={X.shape[2]} dims/event")

D = torch.load(ROOT / "outputs" / "torch_dict" / "D_global.pth", weights_only=False).numpy()
R = torch.load(ROOT / "outputs" / "torch_dict" / "R_global.pth", weights_only=False).numpy()
print(f"D shape: {D.shape}  (SVD_dim={D.shape[0]}, K={D.shape[1]} atoms)")
print(f"R shape: {R.shape}  (K={R.shape[0]}, N={R.shape[1]})")

segs = pd.read_csv(ROOT / "outputs" / "segments_L64.csv")
print(f"segments: {len(segs)} rows")
n_persons = segs["participant"].nunique()
print(f"  persons: {n_persons}")
print(f"  avg segs/person: {len(segs)/n_persons:.1f}")
print(f"  per person: {segs.groupby('participant').size().to_dict()}")

labels = pd.read_csv(ROOT / "outputs" / "torch_dict" / "atom_labels_v2.csv", encoding="utf-8-sig")
print(f"\natom labels ({len(labels)} atoms):")
for _, row in labels.iterrows():
    print(f"  atom{int(row['atom_id'])}: {row['label']}")
