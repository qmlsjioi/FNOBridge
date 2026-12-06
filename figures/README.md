# Figures

The PDFs are the individual graphics included in the FNOBridge manuscript. Each has an editable SVG with the same name.

| Figure | Content | Files |
|---|---|---|
| 1 | CUDA library composition and FNOBridge | [SVG](fig1-library-composition.svg) · [PDF](fig1-library-composition.pdf) |
| 2 | Warp mapping for the selected Fourier modes | [SVG](fig2-selected-mode-warp.svg) · [PDF](fig2-selected-mode-warp.pdf) |
| 3 | Transform schedules and retained mode support | [SVG](fig3-transform-schedules.svg) · [PDF](fig3-transform-schedules.pdf) |
| 4 | A100 forward sweep and spectral comparison with TurboFNO | [SVG](fig4-overall.svg) · [PDF](fig4-overall.pdf) |
| 5 | Dependence on batch, channels, resolution and modes | [SVG](fig5-shape-dependence.svg) · [PDF](fig5-shape-dependence.pdf) |
| 6 | Backward, whole-model, ablation and cross-GPU results | [SVG](fig6-effectiveness.svg) · [PDF](fig6-effectiveness.pdf) |

To redraw Figures 4–6 from the released measurements, run the following from the repository root with NumPy and Matplotlib installed. The original rendering used Matplotlib 3.10.8 and Liberation Sans. Each command writes PDFs, SVGs and PNGs under `rendered-figures/`.

```sh
python figures/plot_overall.py
python figures/plot_shape_effectiveness.py
```

The additional complete-layer comparison with TurboFNO has its own tables. Figure 4(b) shows the C2C spectral path. [Measurement index](../results/README.md)
