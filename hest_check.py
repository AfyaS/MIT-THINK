"""Check HEST-1k breast Xenium samples: shared gene panel and CellViT cell classes.
Before running 
  1. pip install huggingface_hub pyarrow anndata
  2. huggingface-cli login
Downloads about 150 MB of expression files and about 770 MB of CellViT files.
Set CHECK_CLASSES = False to skip the CellViT part.
"""

from collections import Counter
import anndata as ad
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "MahmoodLab/hest"
IDS = ["TENX94", "TENX95", "TENX96", "TENX97", "TENX98", "TENX99",
       "NCBI783", "NCBI784", "NCBI785"]
CONTROL_PREFIXES = ("NegControl", "NegativeControl", "BLANK", "Unassigned",
                    "antisense", "DeprecatedCodeword", "Intergenic")
CHECK_CLASSES = True


def get(path):
    return hf_hub_download(REPO, path, repo_type="dataset")


# 1) Gene panels: genes per sample and the set shared by all nine
panels = {}
for sid in IDS:
    adata = ad.read_h5ad(get(f"st/{sid}.h5ad"), backed="r")
    genes = {g for g in adata.var_names if not g.startswith(CONTROL_PREFIXES)}
    panels[sid] = genes
    print(f"{sid}: {len(genes)} genes")

shared = set.intersection(*panels.values())
print(f"\nShared by all nine samples: {len(shared)} genes")
with open("shared_genes.txt", "w") as out:
    out.write("\n".join(sorted(shared)))
print("Wrote shared_genes.txt")

# 2) CellViT classes: reads only the 'class' column of each file
if CHECK_CLASSES:
    print("\nCellViT classes per sample:")
    for sid in IDS:
        table = pq.read_table(get(f"cellvit_seg/{sid}_cellvit_seg.parquet"),
                              columns=["class"])
        counts = Counter(table.column("class").to_pylist())
        total = sum(counts.values())
        summary = ", ".join(f"{k} {v / total:.1%}" for k, v in counts.most_common())
        print(f"{sid}: {total:,} nuclei | {summary}")
