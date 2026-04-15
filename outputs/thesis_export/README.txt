Thesis export artefacts
=======================

baselines_comparison.tex  – LaTeX booktabs table: model comparison
ablation_summary.tex      – LaTeX booktabs table: feature-group ablation
confusion_matrix_*.png    – individual confusion-matrix heat-maps
confusion_matrices_grid.png – 2×2 grid of all confusion matrices
ablation_barplot.png      – grouped bar chart: Accuracy vs Macro-F1 per group

Include in LaTeX with:  \input{outputs/thesis_export/<file>.tex}
Figures with:           \includegraphics[width=\linewidth]{outputs/thesis_export/<file>.png}