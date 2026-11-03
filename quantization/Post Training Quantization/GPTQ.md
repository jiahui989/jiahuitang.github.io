---
layout: default
title: Backstory for Generalized Post Training Quantization (GPTQ)
---

# Backstory for Generalized Post Training Quantization (GPTQ)
Inspired by Optimal Brain Surgeon (OBS) for neural network pruning and Optimal Brain Quantization (OBQ) for PTQ - both leverages the Hessian matrix of second order derivatives to model weight curvature and identify which weights can be safely quantized while minimizing the loss. The key idea is to reformulate quantization as an optimization problem:

$$\arg\min_{\hat{W}} \Vert{} W X - \hat{W} X \Vert{}_2^2$$

While seemingly logical, it faces bottlenecks

* Iteratively greedy searching for the next best weight candidate to quantize across the entire layer introduces $O(d_{\text{in}}^3)$ with $d$ as the number of input channels computational overhead.
* The computational overhead $O(d_{\text{in}}^3)$ comes from removing weights that are quantized from the inverse Hessian matrix through Rank-1 matrix reduction via Sherman-Morrison / Partition Rule formulas.

$$H = 2 X X^T$$
$$\text{New } H^{-1} = \text{Old } H^{-1} - \text{(A Rank-1 Matrix)}$$

**Example**: For a Hessian matrix containing the information and correlation of 3 features, after quantizing the weight column of feature 1, its quantized weights must be frozen and no longer responsible for future compensation.

_<small>DOF: the number of independent parameters, directions, or values that can change or move freely without breaking the rules of that system</small>_

$$\text{New } H^{-1}_{\{2,3\}} = \text{Old Submatrix}_{\{2,3\}} - \frac{1}{(H^{-1})_{1,1}} \cdot \mathbf{v} \mathbf{v}^T$$

$$\text{New\ }H_{\{2,3\}}^{-1}=\underbrace{\text{Old\ Submatrix}_{\{2,3\}}}_{[2\times 2]}-\frac{1}{\underbrace{(H^{-1})_{1,1}}_{[\text{scalar}]}}\cdot \underbrace{\mathbf{v}}_{[2\times 1]}\underbrace{\mathbf{v}^T}_{[1\times 2]}$$

From the mechanism of updating the inverse Hessian matrix, a $(d_{\text{col}} \times d_{\text{col}})$ Rank-1 matrix update is observed when a weight/element is updated - _Per Step Cost_. This operation is the main bottleneck of OBQ.

$$\text{Total Complexity per Layer} = d_{\text{row}} \times d_{\text{col}} \times O(d_{\text{col}}^2) \text{ operations per step} = \mathcal{O}(d_{\text{row}} \cdot d_{\text{col}}^3)$$

$$\text{Total Complexity per Layer} =
\underbrace{d_{\text{row}}}_{\substack{\text{independent rows} \\ \text{(each has its own } \mathbf{H}^{-1}\text{)}}}
\times
\underbrace{\Big(
\underbrace{d_{\text{col}}}_{\text{steps per row}}
\times
\underbrace{O(d_{\text{col}}^2)}_{\text{rank-1 downdate of } \mathbf{H}^{-1}}
\Big)}_{\text{per-row cost} \,=\, O(d_{\text{col}}^3)}
= O(d_{\text{row}} \cdot d_{\text{col}}^3)$$

Due to the sequential nature of weight quantization and Hessian matrix updates, the continuous read/write (R/W) operations during Rank-1 updates create a memory-bandwidth intensive process (VRAM bottleneck).

# Generalized Post Training Quantization (GPTQ)

GPTQ addresses the computational complexity and memory-bounded OBQ process by  
## Replacing greedy searching of weights that results in the least quantization error with a fixed-order quantization approach.
Greedy searching initially finds weights to quantize that would result in the least quantization error, pushing high-sensitivity weights toward the end. Towards the end of quantizing the layer, most remaining weights have small impact, so the sequence is efficient.

Fixed-order quantization may allow quantization of highly sensitive weights early or midway, which potentially increases quantization error early. However, it has more remaining weights to absorb the compensation, and the overall complexity is much lower.

Both methods yield identical final quantization errors, but fixed order has a lower computational complexity of $\mathcal{O}(d_{\text{row}} \cdot d_{\text{col}}^2, \, d_{\text{col}}^3)$.

## Lazy batch update of weights
Instead of immediately propagating the quantization error to the remaining unquantized weights (a sequence of memory-bound rank-1 operations), the quantization error is accumulated as a block of matrix updates.

Upon intrablock weight update for a block of size $B$, $E$ is multiplied by a sliced section of the precomputed Cholesky factor of the inverse Hessian matrix of the remaining unquantized weights $U_{\text{slice}}$.

$$\Delta W_{\text{remaining}} = E \times U_{\text{slice}}, \quad \Delta W_{\text{remaining}} \in \mathbb{R}^{d_{\text{row}} \times (d_{\text{col}} - B)}$$

This adjustment matrix maps how the quantization errors introduced by the current block of columns require compensating adjustments in the remaining unquantized columns across their respective rows.

_<small>**Note**: The adjustment matrix is calculated under General Matrix-Matrix Multiplication (GEMM) Level 3 BLAS with arithmetic complexity of $2{n}^3$ and time complexity of $O\Big(n^3\Big)$ under the standard dense linear algebra model.</small>_

Then, the unquantized weight matrix is subtracted with this adjusting matrix $\Delta W_{\text{remaining}}$, resulting in an updated remaining unquantized weight matrix. The quantized weight matrix is retained separately.

## Cholesky Reformulation of Inverse Hessian Matrix
OBQ quantizes one weight at a time $W_q$ and compensates the remaining weights $F$:
$$\delta_F = -\frac{w_q - \text{quant}(w_q)}{[H_F^{-1}]_{qq}} \cdot (H_F^{-1})_{:,q}$$

The inverse Hessian relative to the quantized weight $q$ is removed by Gaussian elimination (performed after every weight), forming a smaller $(d-1) \times (d-1)$ matrix for the next iteration:

$$H_{-q}^{-1} = H^{-1} - \frac{1}{[H^{-1}]_{qq}} H^{-1}_{:,q} H^{-1}_{q,:}$$

GPTQ quantizes weights by columns in a fixed left-to-right order and precomputes the Cholesky square roots of the inverse Hessian matrix into the static upper-triangular matrix $U$ upfront, resulting in a more efficient implementation.

Piecewise formula for all elements of $L_{ij}$:

$$L_{ij} = \begin{cases}
0 & \text{if } i < j \quad \text{(Above Diagonal)} \\[6pt]
\sqrt{A_{jj} - \sum_{k=1}^{j-1} L_{jk}^2} & \text{if } i = j \quad \text{(Diagonal)} \\[12pt]
\frac{1}{L_{jj}} \left( A_{ij} - \sum_{k=1}^{j-1} L_{ik} L_{jk} \right) & \text{if } i > j \quad \text{(Below Diagonal)}
\end{cases}$$

This makes up the Cholesky decomposition of the inverse Hessian matrix for GPTQ, $U$:
$$H^{-1} = LL^\top = U^\top U, \quad U = L^\top$$

The Cholesky inverse Hessian matrix is used in updating the remaining weights using lazy batching.

$$W_{:,\,i+B:} \leftarrow W_{:,\,i+B:} - E \, U_{i:i+B,\; i+B:}$$

# Computation Complexity of GPTQ
The computational complexity comes from the 2 largest computation stages in GPTQ:
1. One-time Cholesky decomposition of the inverse Hessian: $\mathcal{O}(d_{\text{col}}^3)$
2. Interblock error propagation
    * The computational complexity of a single group of blocks is $\mathcal{O}(d_{\text{row}})\cdot\mathcal{O}(d_{\text{col}})\cdot B$, where $B$ is the block's group size.
    * In a single model layer, there are approximately $\frac{d_{\text{col}}}{B}$ blocks.
    * The total complexity per layer is:

$$
\begin{aligned}
\text{Total Complexity per Layer} &=
O\Bigg(
\underbrace{d_{\text{row}} \cdot d_{\text{col}} \cdot B \cdot \frac{d_{\text{col}}}{B}}_{\text{block-wise error propagation}}
+
\underbrace{d_{\text{col}}^3}_{\text{Cholesky (one-time)}}
\Bigg) \\
&= O\Big(
\underbrace{d_{\text{row}} \cdot d_{\text{col}}^2}_{\text{propagation}}
+
\underbrace{d_{\text{col}}^3}_{\text{Cholesky}}
\Big)
\end{aligned}
$$
