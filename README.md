# Reading the Neighborhood: Does the Arrangement of Cells in Routine Tissue Images Predict Gene Activity in Breast Cancer?

**Author:** Afya Shaikh

**What this repo is:** early data checks for my MIT THINK proposal

## The project in one paragraph

My project asks: **does the way cells are arranged (how close together they are, how they cluster) help predict which genes are active, beyond knowing each cell's type, its shape, and which kinds of cells are nearby?** All data come from a free public dataset called [HEST-1k](https://huggingface.co/datasets/MahmoodLab/hest) (Jaume et al., 2024).

## What this repo does (and doesn't )

These scripts **do not answer the research question yet.** They check that the data are usable before I start the real analysis:

1. Do the tissue samples measure the same genes?
2. Does every sample come with cell-type labels from the image?
3. Can each cell in the image be matched to the same cell in the gene data?

No gene activity values are used to train or test any model here.

## Files

| File | What it is |
|---|---|
| `hest_check.py` | **Check 1:** which genes the samples share, and what cell types are labeled |
| `shared_genes.txt` | Result of Check 1: the 280 genes found in all nine group A samples |
| `gene_groups.csv` | The immune genes and comparison genes I'll use in the project |
| `registration_pilot.py` | **Check 2:** matching cells in the image to cells in the gene data |
| `registration_pilot_results/` | Result of Check 2 for two samples, NCBI783 and TENX199 |

## Words you'll see

| Word | Meaning |
|---|---|
| **H&E image** | The standard pink-and-purple microscope picture of a tissue slice |
| **Xenium** | A machine that measures gene activity inside individual cells and records where each cell is |
| **CellViT** | A published AI model that finds every cell nucleus in an H&E image and labels its type |
| **Section** | One tissue slice. Some patients have two. |
| **Cohort A / Cohort B** | My two groups of patients (5 in A, 11 in B) |
| **Nucleus** | The center of a cell; it's what shows up most clearly in the images |

---

## Check 1: Do the samples share genes, and are cells labeled?

**Script:** `hest_check.py`

**What it does**

1. Downloads the gene list for each of the nine cohort A sections. It doesn't load the gene activity values.
2. Removes "control" entries, which are quality-check probes, not real genes.
3. Finds the genes measured in **all nine** sections and saves them to `shared_genes.txt`.
4. Downloads CellViT's cell labels for each section and counts how many cells got each label.

**Cohort A samples**

| Patient | Sections |
|---|---|
| 1 | TENX98, TENX99 |
| 2 | TENX95, TENX97 |
| 3 | TENX94, TENX96 |
| 4 | NCBI784, NCBI785 |
| 5 | NCBI783 |

**Results**

- **Genes:** the sections measure 280, 313 or 380 genes, but **all nine share the same 280 genes.** That's what I'll use.
- **Cell labels:** CellViT uses five labels. Here is how common each one was:

| Label | What it means | Share of cells |
|---|---|---|
| Neoplastic | Cancer cells | 11–43% |
| Connective | Support tissue cells | 29–84% |
| Inflammatory | Immune cells | 2–25% |
| Epithelial | Normal lining cells | 0–5% |
| Dead | Dead cells | about 0% |

**What I learned**

- The "epithelial" and "dead" labels are almost never used. So I'll combine epithelial with cancer cells into one group, and leave out dead cells.
- In the lobular tumor (TENX94 and TENX96), 83–84% of cells are labeled "connective." That might be real, or the model might be mislabeling small, scattered cancer cells. I'll check this in the real project.
- Two slices from the same tumor have similar label mixes, which suggests the labels are consistent.

---

## Gene groups (`gene_groups.csv`)

My main prediction is that **immune genes** will depend most on cell arrangement. To test that fairly, I compare them with **similar non-immune genes** picked by a fixed rule, so I can't choose genes that make my idea look good.

Immune genes come from **LM22**, a published list of 547 genes that tell 22 kinds of immune cells apart (Newman et al., 2015).

**Each row of the file is one gene:**

| Column | Meaning |
|---|---|
| `gene` | Gene name |
| `in_cohortA_panel` | 1 = measured in cohort A |
| `in_cohortB_panel` | 1 = measured in cohort B (from Janesick et al., 2025) |
| `in_LM22` | 1 = on the LM22 immune gene list |
| `group` | How I use the gene (below) |

**Groups:**

| Group | Number of genes | What it's for |
|---|---|---|
| `primary_shared_immune` | 15 | My main immune genes (measured in both cohorts) |
| `shared_comparison_pool` | 64 | Non-immune genes to compare against |
| `shared_comparison_pool_excluded_in_sensitivity` | 11 | Genes that act somewhat like immune genes but aren't on LM22 (e.g., CD163, LYZ). I use them, then rerun without them as a double-check. |
| `cohort_specific_immune` | 49 | Immune genes measured in only one cohort (extra analyses) |
| `cohort_specific_other` | 331 | Other genes measured in only one cohort |

**The 15 main immune genes:** BANK1, CCL5, CCR7, CD27, CD3E, CD68, CD8A, CPA3, CTLA4, GPR183, IL7R, MMP12, MS4A1, TRAC, TRAF4.

---

## Check 2: Can cells in the image be matched to cells in the gene data?

**Script:** `registration_pilot.py`

**Why this matters.** My project needs to know, for every cell in the H&E image, which cell it is in the gene data. If they can't be matched, the project can't work.

**What it compares.** HEST gives two sets of nucleus outlines for each sample, already lined up on the same image:

- **Blue: CellViT outlines,** found by AI in the H&E image.
- **Orange: Xenium outlines,** found by the Xenium machine.

The script checks how well the two sets of outlines agree.

**How it works**

1. **Pick a random spot.** It splits the image into 200 × 200 micrometer squares and randomly picks one. It doesn't look at match quality first, so I couldn't pick a spot that looks good.
2. **Find possible pairs.** For each blue outline, it looks for orange outlines whose centers are within 4 micrometers. It keeps only pairs whose shapes overlap enough (an overlap score, "IoU," of at least 0.3 out of 1).
3. **Match one-to-one.** The best-overlapping pairs are matched first, and each nucleus can only be matched once.
4. **Save results.** It saves summary numbers, every match, and a picture of both sets of outlines.

**Results**

| | NCBI783 (cohort A) | TENX199 (cohort B) |
|---|---|---|
| CellViT nuclei in the square | 126 | 218 |
| Xenium nuclei in the square | 158 | 397 |
| **CellViT nuclei matched** | **92.9%** | **87.2%** |
| **Xenium nuclei matched** | **75.3%** | **47.4%** |
| Typical distance between matched centers | 0.53 µm | 1.22 µm |
| Typical overlap score (out of 1) | 0.73 | 0.61 |

For scale, a cell nucleus is roughly 5–10 µm across, so a 0.5–1.2 µm offset is small.

**What I learned**

- **Matching works.** Almost all the cells CellViT finds have a clear Xenium partner, and they line up closely.
- **Xenium finds more nuclei than CellViT,** especially in TENX199, so only about half of Xenium's nuclei got matched there. Many unmatched ones are small or thin.
- **Why that matters:** if CellViT tends to miss certain cells, like small immune cells, the matched cells won't represent the whole tissue. In the real project, I'll check match rates by cell type and size.

**Limits of this check**

- It covers just **one small square per sample**, so it shows the idea works, not how well it works across a whole slide.
- It checks whether **two methods agree**, which isn't the same as proving both are right.
- I looked at matches only through the overlay picture. A side-by-side view of matched and unmatched cells is a next step.

**Next steps:** more random squares per sample, all 21 breast samples, match rates by cell type and size, and testing other matching cutoffs.

---

## How to run it

```bash
python hest_check.py
python registration_pilot.py                   # NCBI783
python registration_pilot.py --sample TENX199
python registration_pilot.py --self-test       # quick test, no download needed
```
---
## References are in the proposal
