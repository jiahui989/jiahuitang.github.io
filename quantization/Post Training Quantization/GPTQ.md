# Backstory for Generalized Post Training Quantization (GPTQ)
Inspired by Optimal Brain Surgeon (OBS) for neural network pruning and Optimal Brain Quantization (OBQ) for PTQ - both leverages the Hessian matrix of second order derivatives to model weight curvature and interaction. OBS aims in eliminating  insignificant weights for the final prediction while OBQ greedily searches for the single next unquantized model weight across the entire layer for quantization to yield the least quantization error. With the Hessian matrix that captures the correlation between weights and how each weights affect the activation gradient and its neighbouring weights, upon a single weight quantization, it adjusts other unquantized weights accordingly to supress the layer's and overall quantization error by minimizing the reconstruction error:
$$\arg\min_{\hat{W}} \Vert{} W X - \hat{W} X \Vert{}_2^2$$


While seemingly logical, it faces bottlenecks

* Iteratively greedy searching for the next best weight candidate to quantize across the entire layer introduces $O(d_{\text{in}}^3)$ with $d$ as the number of input channels computational overhead. This makes quantization computationally expensive and time consuming.
* The computational overhead $O(d_{\text{in}}^3)$ comes from removing weights that are quantized from the inverse Hessian matrix through Rank-1 matrix reduction via Sherman-Morrison / Partition Rule formula.
$$H = 2 X X^T$$
$$\text{New } H^{-1} = \text{Old } H^{-1} - \text{(A Rank-1 Matrix)}$$

**Example**: For a Hessian matrix containing the information and correlation of 3 features, after quantizing the weight column of feature 1, its quantized weights must be frozen and no longer responsible in compensating future errors. To eliminate its degree of freedom (DOF) in the quantization process, OBQ must compute an updated $H^{-1}$ for the remaining active features (a 2 × 2 inverse Hessian matrix exclusively for features 2 and 3.). 

_<small>DOF: the number of independent parameters, directions, or values that can change or move freely without breaking the rules of that system</small>_

$$\text{New } H^{-1}_{\{2,3\}} = \text{Old Submatrix}_{\{2,3\}} - \frac{1}{(H^{-1})_{1,1}} \cdot \mathbf{v} \mathbf{v}^T$$

$$\text{New\ }H_{\{2,3\}}^{-1}=\underbrace{\text{Old\ Submatrix}_{\{2,3\}}}_{[2\times 2]}-\frac{1}{\underbrace{(H^{-1})_{1,1}}_{[\text{scalar}]}}\cdot \underbrace{\mathbf{v}}_{[2\times 1]}\underbrace{\mathbf{v}^{T}}_{[1\times 2]}$$

From the mechanism of updating the inverse Hessian matrix, a $(d_{\text{col}} \times d_{\text{col}})$ Rank-1 matrix update is observed when a weight/element is updated - _Per Step Cost_. This operation repeats for every $d_{\text{col}}$ in the row - _Repetition Cost Per Row_. Thus, the total complexity is:.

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
## Replacing greedy searching of weights that results in the least quantization error to a fixed order quantization approach.
Greedy searching initially find weights to quantize that would resulted in the least quantization error, pushing high sensitivity weights towards the end. Towards the end of quantizing the layer, most model weights are frozen and the remaining weights has to absorb the accumulated quantization error. Thus, the error introduced is overflowed to the layer output.

Fixed-order quantization may allows quantization of high sensitive weights up at front or midway, which potentially increases quantization error early. However, they have more remaining weights to absorb the high quantization error introduced.

Both methods yields identical final quantization errors but with fixed order owning a lower computational complexity of $\mathcal{O}(d_{\text{row}} \cdot d_{\text{col}}^2, \, d_{\text{col}}^3)$.

## Lazy batch update of weights
Instead of immediately propagating the quantization error to the remaining unquantized weights (a sequence of memory-bound rank 1 operation), the quantization error are accumulated as a block of matrix $E \in \mathbb{R}^{(d_{\text{row}} \times B)}$ during intrablock update in fast SRAM. 

Upon intrablock weights update for block of size $B$, $E$ is multiplied by a sliced section of the precomputed Cholesky factor of the inverse Hessian matrix of the remaining unquantized weight $U_{\text{slice}} \in \mathbb{R}^{B \times (d_{\text{col}} - B)}$, resulting in an adjustment matrix of:

$$\Delta W_{\text{remaining}} = E \times U_{\text{slice}}, \Delta W_{\text{remaining}} \in \mathbb{R}^{d_{\text{row}} \times (d_{\text{col}} - B)}$$

This adjustment matrix maps how the quantization errors introduced by the current block of columns require compensating adjustments in the remaining unquantized columns across their respective rows. This adjustment matrix maps how the quantization errors introduced by the current block of columns require compensating adjustments in the remaining unquantized columns across their respective rows.

_<small>**Note**: The adjustment matrix is calculated under General Matrix-Matrix Multiplication (GEMM) Level 3 BLAS with arithmetic complexity of $2{n}^3$ and time complexity of $O\Big(n^3\Big)$ under the same memory traffic $O\Big(n^2\Big)$._</small>

Then, the unquantized weight matrix will be subtracted with this adjusting matrix $\Delta W_{\text{remaining}}$, resulting in an updated remaining unquantized weight matrix. The quantized weight matrix in SRAM are written to replace its unquantized counterpart in VRAM. Through accumulating them at the end of every intrablock update, the VRAM will have the full quantized weight matrix at the end of all intrablock updates. 

## Cholesky Reformulation of Inverse Hessian Matrix
OBQ quantizes one weight at a time $W_q$ and compensate the remaining weights $F$:
$$\delta_F = -\frac{w_q - \text{quant}(w_q)}{[H_F^{-1}]_{qq}} \cdot (H_F^{-1})_{:,q}$$

The inverse Hessian relative to the quantized weight \(q\) is removed by Gaussian elimination (performed after every weight), forming a smaller $(d-1) \times (d-1)$ matrix for the next iteration:

$$H_{-q}^{-1} = H^{-1} - \frac{1}{[H^{-1}]_{qq}} H^{-1}_{:,q} H^{-1}_{q,:}$$

GPTQ quantizes weights by columns in a fixed left to right order and precompute the Cholesky square roots of the inverse Hessian matrix into the static upper-triangular matrix $U$ upfront, resulted in the same error propagation as OBQ but as its normalized square root counterpart. Both OBQ and GPTQ optimizes for the same reconstruction error objective but GPTQ achieves numerical stability by factorizing the inverse Hessian matrix once at the beginning, eliminating the FP rounding error accumulation that causes numerical instability, drifting and distortion in iterative updates. 

Piecewise formula for all elements of $L_{ij}$
<div style="overflow-x: auto; margin-bottom: 20px;">

$$L_{ij} = \begin{cases} 
0 & \text{if } i < j \quad \text{(Above Diagonal)} \\[6pt]
\sqrt{A_{jj} - \sum_{k=1}^{j-1} L_{jk}^2} & \text{if } i = j \quad \text{(Diagonal)} \\[12pt]
\frac{1}{L_{jj}} \left( A_{ij} - \sum_{k=1}^{j-1} L_{ik} L_{jk} \right) & \text{if } i > j \quad \text{(Below Diagonal)}
\end{cases}$$

</div>

This makes up the Cholesky Decomposition of Inverse Hessian Matrix for GPTQ, $U$:
$$H^{-1} = LL^\top = U^\top U, \quad U = L^\top$$

The Cholesky Inverse Hessian Matrix is used in updating the remaining weights using [lazy batching](#lazy-batch-update-of-weights).

$$W_{:,\,i+B:} \leftarrow W_{:,\,i+B:} - E \, U_{i:i+B,\; i+B:}$$

# Computation Complexity of GPTQ
The computational complexity comes from 2 largest computation stages in GPTQ:
1. One-Time Cholesky Decomposition of Inverse Hessian: $\mathcal{O}(d_{\text{col}}^3)$
2. Interblock Error Propagation
    * The computation complexity of a single group of blocks are $\mathcal{O}(d_{\text{row}})\cdot\mathcal{O}(d_{\text{col}})\cdot B$, where $B$ is the block's group size.
    * In a single model layer, there are approximately $\frac{d_{\text{col}}}{B}$.
    * The total complexity per layer is:
    <div style="overflow-x: auto; margin-bottom: 20px;">

    $$\text{Total Complexity per Layer} =
    O\Bigg(\underbrace{d_{\text{row}} \cdot d_{\text{col}} \cdot B \cdot \frac{d_{\text{col}}}{B}}_{\text{block-wise error propagation}} + \underbrace{d_{\text{col}}^3}_{\text{Cholesky (one-time)}} \Bigg) = O\Big(
    \underbrace{d_{\text{row}} \cdot d_{\text{col}}^2}_{\text{propagation}} + \underbrace{d_{\text{col}}^3}_{\text{Cholesky}} \Big)$$

    </div>