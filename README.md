# **ORPO: Monolithic Preference Optimization without a Reference Model**

A small, fully reproducible implementation of *ORPO* (Odds Ratio Preference Optimization) and a proposed extension, written for a paper-implementation project.

> *Paper:* J. Hong, N. Lee, J. Thorne, ORPO: Monolithic Preference Optimization without Reference Model, arXiv:2403.07691, 2024.
> *Official code:* https://github.com/xfactlab/orpo

## Overview

Aligning a language model with human preferences usually takes several stages: supervised fine-tuning (SFT), then a preference stage that needs a reward model or a frozen reference model. ORPO merges these into *one stage and one model*. It adds a single odds-ratio penalty to the standard SFT loss:


L = L_SFT + λ · L_OR
L_OR = -log σ( log [ odds(y_w | x) / odds(y_l | x) ] ),   odds(y|x) = P(y|x) / (1 - P(y|x))


where y_w is the chosen response, y_l the rejected response, and λ weights the penalty.

## What this project contains

1. *Implementation of ORPO* from the paper's equations, compared with SFT.
2. *A proposed improvement* (our own idea), described below.
3. *Evaluation* over 5 seeds with paired comparisons of the proposed method against ORPO.
4. *Extra baselines in orpo_toy.py only:* SFT + DPO and a λ sweep (0.1, 0.5, 1.0). The notebook compares SFT, ORPO and the proposed method.

## Motivation: gaps in the original method

Reading the paper critically, its own appendices show four weaknesses:

1. *λ is sensitive.* With a larger λ, MT-Bench scores drop on extraction, math and reasoning, which need exact answers, while open-ended categories improve (paper Appendix E).
2. *The chosen likelihood can fall.* At λ = 1.0 the chosen log-probability decreases together with the rejected one, so part of SFT's domain adaptation is lost (paper Fig. 9).
3. *Lower per-input diversity.* ORPO models show higher similarity between samples for the same prompt than DPO models (paper Table 4).
4. *Every preference pair is weighted equally.* The loss ignores how large the preference gap is, so near-ties and noisy labels count as much as clear pairs.

Our improvement targets gaps 1 and 2. Gaps 3 and 4 are left for future work.

## Proposed improvement: λ warm-up + chosen-likelihood anchor

- *λ warm-up:* λ is ramped linearly from 0 to its maximum over the first 30% of training, so early training is plain SFT and the model adapts to the domain before the penalty grows.
- *Chosen-likelihood anchor:* a hinge term γ · max(0, floor − ℓ_w), where floor is the running peak of the chosen log-probability (EMA 0.95) minus τ. If the chosen likelihood drops more than τ below its best value, the term pushes it back up. We use γ = 1.0 and τ = 0.1.
- Without the warm-up and the anchor (constant λ, γ = 0), the method is original ORPO. In the notebook, use method="orpo" for that, so the comparison is fair.

## Repository contents

| File | Description |
|---|---|
| orpo_implementation.ipynb | Main notebook: ORPO, the improvement, and the comparison. *Start here.* |
| orpo_toy.py | The same experiment as a script, with extra baselines (DPO, λ sweep) and figures. |
| orpo_opt125m.py | PyTorch version for OPT-125M on HH-RLHF. *Untested*: written but not run. |
| ORPO_results.pdf | Results summary from orpo_toy.py. |
| ORPO_notebook_output.pdf | Printed output of the notebook. |
| results.json | Raw numbers behind the results. |

## Quick start

Requirements: Python 3, numpy, matplotlib. No GPU and no downloads.

bash
pip install numpy matplotlib
jupyter notebook orpo_implementation.ipynb     # then: Restart & Run All
# or
python orpo_toy.py                             # full experiment, saves PNG figures and results.json
python orpo_toy.py --seeds 2 --steps 500       # faster run


The notebook takes a few minutes at most on a normal laptop. The 5-seed comparison prints nothing until it finishes, so a silent cell is not a freeze.

## Method details

- *Model:* a tiny autoregressive language model whose next-token logits form a table indexed by (prompt, previous token).
- *Data:* synthetic preference pairs. Chosen and rejected responses come from two different but overlapping token distributions, like real pairs that share topic and vocabulary.
- *Gradient:* the ORPO gradient is derived analytically and checked against finite differences (error about 1e-11).
- *Training:* Adam, batch size 8, 1,500 steps, 4,000 training and 500 test pairs per seed.
- *Metrics (test set):* preference accuracy, log-odds margin, and the average log-probability of chosen and rejected responses.

## Results (toy model, 5 seeds, mean ± std)

| Method | Accuracy | Margin | Chosen log-prob | Rejected log-prob |
|---|---|---|---|---|
| SFT only | 0.924 ± 0.040 | 1.49 ± 0.23 | -1.372 | -2.627 |
| ORPO (λ=1.0) | 0.975 ± 0.015 | 2.74 ± 0.29 | -1.412 | -3.861 |
| ORPO + warm-up + anchor (ours) | 0.969 ± 0.016 | 2.48 ± 0.35 | -1.395 | -3.606 |

The full table, including DPO and the λ sweep, is in ORPO_results.pdf.

*Findings*
- ORPO raises preference accuracy over SFT by pushing the likelihood of rejected responses down.
- The proposed extension keeps the chosen log-probability higher than ORPO in 5 of 5 paired seeds (+0.017 on average), but with a lower margin and accuracy.
- It behaves much like ORPO with a smaller λ, so we report it as a *trade-off, not a clear improvement*.

## Limitations

- The model is a *toy* and the data are *synthetic*. The results illustrate how the loss behaves. They say nothing about real language-model quality and do not reproduce the paper's benchmark numbers (AlpacaEval, MT-Bench).
- The code was written from the paper's equations and *does not use the authors' code*.
- orpo_opt125m.py has not been run.
- Five seeds is a small sample, and the hyperparameters of the extension (γ, τ, warm-up fraction) were fixed in advance, not tuned.

## Future work

1. *Scale:* run larger models and datasets (OPT-125M up to 7B, HH-RLHF, UltraFeedback) with several seeds and confidence intervals.
2. *Richer evaluation:* MT-Bench by category, safety checks and diversity metrics, not only preference accuracy.
3. *Score-gap weighting:* weight each pair by its preference score gap to reduce the effect of near-ties and noisy labels (gap 4 above).
4. *Adaptive λ:* adjust λ automatically from the current margin and chosen log-probability instead of a fixed schedule.
5. *Broader comparison:* IPO, KTO and reference-free methods such as SimPO.
6. *Length-aware term:* report win rate against response length, since judge models often favour longer answers.

## Reference

bibtex
@article{hong2024orpo,
  title   = {ORPO: Monolithic Preference Optimization without Reference Model},
  author  = {Hong, Jiwoo and Lee, Noah and Thorne, James},
  journal = {arXiv preprint arXiv:2403.07691},
  year    = {2024}
}
