# HKAN-AMG

ACM and Wiki are included as example datasets. More datasets will be added later.

PowerShell:

```powershell
foreach ($s in 42,43,44) {
  python train.py --dataset ACM --seed $s --save_dir outputs/ACM_seed_$s
}

foreach ($s in 42,43,44) {
  python train.py --dataset Wiki --seed $s --save_dir outputs/Wiki_seed_$s
}
```

Bash:

```bash
for s in 42 43 44; do
  python train.py --dataset ACM --seed "$s" --save_dir "outputs/ACM_seed_$s"
done

for s in 42 43 44; do
  python train.py --dataset Wiki --seed "$s" --save_dir "outputs/Wiki_seed_$s"
done
```

Results are saved in `outputs/`.

## Dataset sources

The full paper uses public datasets. Sources:

- Cora, PubMed: https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Planetoid.html
- Photo, Computers: https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Amazon.html
- Wiki, BlogCatalog: https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.AttributedGraphDataset.html
- LastFMAsia: https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.LastFMAsia.html
- ACM: included in `data/ACM/processed.npz`
