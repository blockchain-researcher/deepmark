# Beyond Robustness: On the Unforgeability Trade-offs in Statistical DNN Watermarking

This repository contains the source code for the paper *Beyond Robustness: On the Unforgeability Trade-offs in Statistical DNN Watermarking*, presented at VCRIS 2025.

## Abstract

Statistical watermarking frameworks for Deep Neural Networks (DNNs) often rely on a regularization term to embed a verifiable signature. While this technique is known to improve robustness against removal attacks, its impact on unforgeability remains poorly understood. This paper provides the first empirical diagnosis of a fundamental paradox: the very regularization mechanism used to enhance watermark robustness is the direct cause of the system’s vulnerability to forgery. Our analysis reveals that this failure is not a flaw in the statistical test, but rather a predictable manifestation of spurious correlations in the high-dimensional weight space—a vulnerability directly exacerbated by the embedding process itself.

Through an in-depth case study of the DeepMark framework as a representative example, we demonstrate that strong regularization, while decreasing the p-value for the owner’s key, inadvertently imposes an overly rigid structure on the model’s weights. This increases the probability of a random key yielding a statistically significant correlation by chance. We identify a critical “ownership deadlock” regime where a model is robustly watermarked (owner’s p-value ≈ 10⁻¹⁰²) yet simultaneously forgeable (random key p-value of 0.022).

We conclude that statistical significance is a fragile and insufficient proxy for security in this class of methods. Our work serves as a cautionary analysis, urging a shift away from purely statistical metrics toward cryptographically grounded principles that are immune to this failure mode.

## Code Structure

*   `deepmark.py`: This file contains the core implementation of the DeepMark statistical watermarking framework as described in the paper. It includes the logic for watermark embedding and verification.
*   `attacks.py`: This file implements the forgery attack described in the paper. It contains the necessary functions to test the unforgeability of a watermarked model.
*   `run_experiments.py`: This script executes the experiments presented in the paper. It trains a model, embeds a watermark using `deepmark.py`, and then runs the forgery attack from `attacks.py` to reproduce the "ownership deadlock" phenomenon.

## Running the Experiments

To replicate the findings of the paper, you can run the main experiment script:

```bash
python run_experiments.py
```

This will perform the full workflow:

1.  Train a DNN on the specified dataset.
2.  Embed a watermark into the model's weights using the DeepMark methodology.
3.  Perform a verification check to confirm the owner's key.
4.  Launch a forgery attack by testing a large number of random keys against the watermarked model.
5.  Print the p-values for both the owner's key and any successful forgery attempts, demonstrating the trade-offs discussed in the paper.

For more detailed configuration, please refer to the arguments within `run_experiments.py`.
