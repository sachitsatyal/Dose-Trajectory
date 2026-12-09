# Attention-Based Hierarchical Graph Autoencoder for Dose-Specific Single-Cell Resistance Dynamics

Research code for the paper published in *BMC Bioinformatics* (2026):

> Satyal S., Long T., Gao J. **Attention-based hierarchical graph autoencoder for dose-specific single-cell resistance dynamics.** *BMC Bioinformatics*, 2026. [doi:10.1186/s12859-026-06564-3](https://doi.org/10.1186/s12859-026-06564-3)

Most models of drug response treat each dose as a separate category, which limits what they can say about doses between or beyond the ones they were trained on. This model treats dose as a continuous path. Trained on single-cell data from ovarian cancer cells exposed to rising doses of the PARP inhibitor olaparib, it:

- **predicted the response at a higher dose it never saw** (cosine similarity 0.98),
- **beat CPA**, a widely used perturbation model, at reconstructing held-out cells (Pearson r 0.68 vs 0.61),
- **revealed a sharp shift in cell state between doses T40 and T80** that persists even when resistance labels are removed from its inputs.

How it works: one graph per dose links pathways, genes and cells; an LSTM learns how the response changes from one dose to the next; and multi-head attention reconstructs all three levels, so the attention weights show which pathways and genes drive the response.

**Built with:** Python, PyTorch, PyTorch Geometric (NNConv, multi-head attention), LSTM dose encoding, pandas, NumPy, SciPy, scikit-learn, GSEApy, NetworkX, UMAP, seaborn, Jupyter; tuned with Optuna; trained on an NVIDIA H100 GPU.

This is the code as used for the paper: Jupyter notebooks run in order, not a packaged library. For a tested, installable tool built on this work, see [PARPi Resistance](https://github.com/sachitsatyal/parpi-resistance) ([live demo](https://huggingface.co/spaces/sawcheet/parpi-resistance-app)).

## Results reported in the paper

- **Extrapolation to an unseen dose.** Trained on doses T1 to T160 only, the model predicts the held-out T320 embedding with cosine similarity 0.983 (MSE 0.041), and extends the latent trajectory to a hypothetical T640.
- **Comparison with CPA.** Better cell reconstruction at held-out T320 (Pearson r 0.68 vs 0.61) and dose extrapolation (cosine similarity 0.983 vs 0.127). CPA is more accurate at resistance-state classification, because it sees the full per-cell expression vector.
- **A non-linear transition.** Embedding drift between adjacent doses jumps between T40 and T80, and the jump persists when resistance labels are removed from the inputs.
- **Interpretability.** Attention consistently prioritizes TP53-regulated transcription and oxidative-stress pathways, and genes including CDKN2A and YBX1.

### Ablations (5-fold cross-validation with held-out doses, validation loss, mean ± SD)

| Model variant | Total | Pathway | Gene | Cell | Resistance |
|---|---|---|---|---|---|
| **Full model** | **0.1601 ± 0.0454** | 0.0050 ± 0.0001 | 0.0488 ± 0.0228 | 0.2834 ± 0.0211 | 0.0200 ± 0.0098 |
| No virtual nodes | 0.3126 ± 0.0821 | 0.0313 ± 0.0061 | 0.1053 ± 0.0321 | 0.4460 ± 0.0562 | 0.1469 ± 0.0421 |
| No attention | 0.2732 ± 0.0653 | 0.0832 ± 0.0382 | 0.1041 ± 0.0385 | 0.4625 ± 0.0454 | 0.1592 ± 0.0423 |
| No LSTM | 0.3103 ± 0.0621 | 0.0143 ± 0.0058 | 0.1354 ± 0.0431 | 0.5384 ± 0.0622 | 0.5543 ± 0.1823 |
| One-hot dose (no LSTM) | 0.2233 ± 0.0322 | 0.0014 ± 0.0008 | 0.0479 ± 0.0153 | 0.3154 ± 0.0423 | 0.0443 ± 0.0176 |
| No pathway layer | 0.1786 ± 0.0361 | — | 0.0084 ± 0.0028 | 0.3510 ± 0.0317 | 0.0873 ± 0.0251 |
| No resistance one-hot | 0.5074 ± 0.0823 | 0.0132 ± 0.0023 | 0.1116 ± 0.0380 | 0.4052 ± 0.0768 | 1.1903 ± 0.3512 |

Values are from Table 1 of the paper.

## Data

[GSE206125](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE206125): single-cell RNA-seq of BRCA2-deficient Kuramochi ovarian cancer cells exposed to escalating olaparib concentrations (T1 to T320), from França et al., *Nature* 2024. After quality control, 8,167 cells remain (399 control, 7,768 treated).

Two archives in this repository hold intermediate results, so later notebooks can run without repeating every step:

| Archive | Contents |
|---|---|
| `Graph_Results.tar.gz` | The per-dose heterogeneous graphs (`HeteroGraphs_ScaledFinal/*.pt`) and node mappings (`Graph_Mappings/*.json`). The same archive is also in `DoseTrajectory/`. |
| `DoseTrajectory/DEG_Results/DEGandPathway.tar.gz` | Differential expression per dose and resistance state, and filtered pathway enrichment results |

Unpack them before running the notebooks:

```bash
tar -xzf Graph_Results.tar.gz
tar -xzf DoseTrajectory/DEG_Results/DEGandPathway.tar.gz -C DoseTrajectory/DEG_Results
```

## Notebooks

Run them in this order from `DoseTrajectory/src/`. The notebooks read and write paths relative to the folder they run in, so adjust the paths at the top of each one to where you unpacked the data.

| Step | Notebook | What it does |
|---|---|---|
| 1 | `PREPROCESS.ipynb` | Quality control (nGene, nUMI, percent mitochondrial), differential expression per dose and resistance state, and co-expression networks |
| 2 | `GRAPH_CONSTRUCTION.ipynb` | Builds node features and the pathway–gene–cell heterogeneous graph for each dose |
| 3 | `Complete Model.ipynb` | The full model: hierarchical encoder with virtual dose nodes, LSTM dose conditioning, attention decoder, training, embedding drift and t-SNE |
| 4 | `CellGene_Evaluation.ipynb` | Cell- and gene-level evaluation, including the no-attention, no-LSTM and no-virtual-node variants |
| 5 | `GenePathway_Evaluation.ipynb` | Gene- and pathway-level evaluation and per-dose metrics |
| 6 | `Ablationfiles.ipynb` | The ablation runs, drift comparisons and the T640 extrapolation |

## Setup

```bash
git clone https://github.com/sachitsatyal/Dose-Trajectory
cd Dose-Trajectory
pip install -r DoseTrajectory/requirements.txt
jupyter notebook
```

The notebooks use PyTorch 2.0+, PyTorch Geometric 2.3+, pandas, NumPy, SciPy, scikit-learn, GSEApy, NetworkX, UMAP and seaborn. The paper's models were trained on one NVIDIA H100 GPU, at 15 to 30 minutes per fold. Loss weights were tuned once with Optuna over 75 trials, outside these notebooks; the tuned weights are set in `Complete Model.ipynb`.

## Citation

```bibtex
@article{satyal2026hierarchical,
  title   = {Attention-based hierarchical graph autoencoder for dose-specific single-cell resistance dynamics},
  author  = {Satyal, Sachit and Long, Teng and Gao, Jean},
  journal = {BMC Bioinformatics},
  year    = {2026},
  doi     = {10.1186/s12859-026-06564-3}
}
```

Please also cite the dataset:

```bibtex
@article{franca2024cellular,
  title   = {Cellular adaptation to cancer therapy along a resistance continuum},
  author  = {Fran{\c{c}}a, Gustavo S. and others},
  journal = {Nature},
  volume  = {631},
  pages   = {876--883},
  year    = {2024},
  doi     = {10.1038/s41586-024-07690-9}
}
```

## Contact

Sachit Satyal, satyalsachit5@gmail.com, [sachitsatyal.github.io](https://sachitsatyal.github.io)

## License

MIT. See [LICENSE](LICENSE).
