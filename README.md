# Mathematical-Expansion

Official repository for "Flexible Isometric Expansion of Compact Language Models: Preserving Old Knowledge While Enabling New Knowledge Growth" (Dingguo Zou, 2026).


• Read Full Preprint Paper: https://doi.org/10.5281/zenodo.24577758


• Companion Paper (Downward Compression): github.com (DOI: https://doi.org/10.5281/zenodo.24512092)



1. Overview

Conventional model expansion requires restarting pre-training from random initialization or relying on rigid block duplication, which induces rank deficiency and discards previously learned representations.
Our Flexible Isometric Expansion framework maps 100% of a pre-trained compact Transformer into an uninitialized larger Transformer across configurable widths, head counts, and depths with zero training steps (Step = 0):
1. Closed-Form Orthonormal Embedding: Constructs a column-orthonormal projection matrix P paired with its orthogonal complement P_perp (condition number 1.0000), eliminating weight replication and collinearity.
2. Exact RMSNorm Equivariance & Epsilon Scaling Law: Folds pre-norm channel gains into downstream linear weights and scales the stabilizer as eps_large = (d_small / d_large) * eps_small.
3. RoPE-Preserving GQA Head Expansion: Uses frequency-aligned head embeddings Q_head to preserve rotary angles across unequal head dimensions while initializing new heads on P_perp with zero output projections for immediate symmetry breaking.
4. SwiGLU Widening & Identity-Residual Depth Expansion: Expands feed-forward layers on P_perp and embeds additional layers as exact identity maps at Step = 0 that begin learning immediately at Step = 1.



##
2. Repository Structure

• verify_upward_isometric_embedding.py: Closed-form Step = 0 synthesis and logit fidelity verification (0.5B to 7.62B)

• train_1000qa_upward_7b.py: Downstream instruction adaptation and retention evaluation

• chat_upward_7b.py: Interactive CLI chat with the Step = 0 synthesized 7.62B model

• chat_trained_7b.py: Interactive CLI chat with the post-adaptation 7.62B model

• requirements.txt: Python dependencies

• paper/: Preprint LaTeX source and compiled PDF

3. Quickstart & Key Results  

Install dependencies:
pip install -r requirements.txt
Run Step = 0 synthesis and verification on CPU:
python verify_upward_isometric_embedding.py
Run downstream adaptation on 1,000 Q&A pairs:
python train_1000qa_upward_7b.py
Key Results (Qwen2.5-0.5B-Instruct to Qwen2.5-7B-Instruct, Step = 0):
• Empty 7.62B Skeleton (Before Mapping): Max Logit Error = 25.032629 | Argmax Match = 0.00% | 20-Token Match = No
• Flexible Isometric (Unscaled eps = 1e-6): Max Logit Error = 0.085488 | Mean Logit Error = 0.007709 | 20-Token Match = Diverges at Token 6
• Flexible Isometric + Epsilon Scaling (eps = 2.5e-7): Max Logit Error = 0.000234 | Mean Logit Error = 0.000009 | Argmax Match = 100.00% | 20-Token Match = True (100% Exact)


4. Citation

Zou, D. (2026). Flexible Isometric Expansion of Compact Language Models: Preserving Old Knowledge While Enabling New Knowledge Growth (Version 1.0). Zenodo. doi.org


