# Intuition of the QuIP family
Quantization benefits from both the weights and hessian being incoherent, i.e. the weights themselves are even in magnitude and the direction requiring good quantization rounding accuracy (Hessian's eigenvectors) is not concentrated in any single coordinate, avoiding any quantization error along specific weight coordinates to be amplified by its Hessian's eigenvalue (which is deteriorating if the sensitivity in that direction is huge). This creates a huge shockwave for subsequent weights to dampen them, leading to further instability in that layer and risks increasing the overall quantization error of the model.

# Quantization with Inherence Processing (QUIP)
QuIP technique starts with incoherence preprocessing and proceed to the core LDL quantization (LDLQ) before incoherence post-processing. Incoherence processing is a principled form of outlier suppresion that produces approximately Gaussian distributed weight matrices via scaling and orthogonally rotating both weight and proxy Hessian. It prepares both of them for LDLQ that combines LDL decomposition, i.e. the square-root-free Cholesky Decomposition on the proxy Hessian and sequential adaptive rounding of weights in a fixed order for later weights updates to compensate the quantization error of its precedings. The main idea of QuIP:

$$\underbrace{\text{Incoherence Preprocessing}}_{\text{Scale + } U, V \text{ rotation}} \longrightarrow \underbrace{\text{LDLQ}}_{\substack{LDL^T(\tilde{H}) \text{ + sequential} \\ \text{error-feedback rounding}}} \longrightarrow \underbrace{\text{Incoherence Postprocessing}}_{\text{Invert } U, V \text{ + unscale}}$$

QuIP acts in the best interest to minimize the reconstruction error of layers' output between the dequantized quantized-weights and the full precision weights: 

$$\ell(\hat{W}) = \mathbf{E}_x\left[\left\|(\hat{W} - W)x\right\|^2\right] = \mathrm{tr}\left((\hat{W} - W)H(\hat{W} - W)^T\right)$$

$$
\small
\begin{aligned}
\ell(\hat{W}) &:\quad\text{ The per-layer objective loss， i.e. reconstruction loss to be minimized.} \\
W \in \mathbb{R}^{m \times n} &:\quad\text{ The original full-precision weight matrix for a given layer.} \\
\hat{W} \in \mathbb{R}^{m \times n} &:\quad\text{ The quantized weight matrix.} \\
x \in \mathbb{R}^{n} &:\quad\text{ An input vector drawn from a calibration set.} \\
\mathbf{E}_x[\cdot] &:\quad\text{ The expectation taken over the random calibration input vectors } x. \\
\|\cdot\|^2 &:\quad\text{ The squared Euclidean ($L_2$) norm of the layer output error.} \\
H &:\quad\text{ The second-moment matrix of the input vectors, interpreted as a proxy Hessian.} \\
\mathrm{tr}(\cdot) &:\quad\text{ The matrix trace operator.}
\end{aligned}
\small
$$

Additionally, [Greedy Local Search](#greedy-local-search) - a fine-tuning-free technique was introduced to further suppress quantization error after the initial LDL quantization pass. 

## Incoherence Preprocessing
Incoherence Preprocessing starts with a Kronecker product of random orthogonal matrices $U \in \mathbb{R}^{m \times m}$ and $V \in \mathbb{R}^{n \times n}$ for incoherence of full precision weights $W \in \mathbb{R}^{m \times n}$ and proxy hessian $H \in \mathbb{R}^{n \times n}, \text{Symmetric Positive Definite (SPD)}$. Kronecker product builds a larger block matrix ($n$, $n$) by sampling them from smaller matrix where its size is the square root of the large block matrix ($\sqrt n$, $\sqrt n$). With Kronecker, the preprocessing  complexity of incoherence of $W$ and $H$ changed from $O(m^2n + n^3)$ to $O(m^{3/2}n + n^{5/2})$ (or from $O(n^3)$ to $O(n^{5/2})$ when $m = n$) while lowering GEVM during inference from $O(n^2)$ to $O(n^{3/2})$.

The proxy Hessian of the calibrated samples with a regularized damping factor for numerical stability is calculated as:

$$H = \frac{1}{N} X^T X, \quad H = H + \alpha * \mathrm{mean}(\mathrm{diag}(H)) I$$

$$
\small
\begin{aligned}
X &:\quad \text{The calibration input activation matrix } (\in \mathbb{R}^{N \times n}\text{, collected over } N \text{ calibration tokens/samples).}\\
H &:\quad \text{The proxy Hessian matrix } (\in \mathbb{R}^{n \times n}), \text{ damped to ensure strict positive definiteness.} \\
\alpha &:\quad \text{The damping hyperparameter } (\in [0, 1]) \text{ controlling regularization strength.} \\
\mathrm{mean}(\mathrm{diag}(H)) &:\quad \text{The average of the diagonal entries of } H, \text{ used to make damping scale-invariant.} \\
I &:\quad \text{The } n \times n \text{ identity matrix.}
\end{aligned}
$$

Before $W$ and $H$ matrix incoherence, diagonal scaling $\tilde{D}$ is applied to both terms to dampen their outliers. Quantizing $W$ with large outliers paired with small entries in $H$ directly increases the quantization step size by forcefully represent standard $W$ values in a limited scale range; Quantizing standard $W$ when its proxy Hessian $H$ contains large outliers amplifies the resulting $W$ quantization error by its large local curvature in $H$. Both scenarios are suboptimal in suppressing $\ell(\hat{W})$. Therefore, $\tilde{D}$ balances the outliers across $W$ and $H$ via the $4^{th}$ root of the diagonal of $H$ to diagonal $W^TW$ ratio:

$$\tilde{D} = \sqrt[4]{\frac{\mathrm{diag}(H)}{\mathrm{diag}(W^T W)}}$$

$$
\small
\begin{aligned}
\tilde{D} &:\quad \text{The } n \times n \text{ diagonal rescaling matrix for balancing the magnitudes of } H \text{ and } W. \\
\sqrt[4]{\cdot} &:\quad \text{The element-wise fourth root applied along the diagonal.} \\
\mathrm{diag}(H) &:\quad \text{The diagonal entries of the damped proxy Hessian matrix } H \text{ (representing input activation scale), i.e. per-channel self-energy.} \\
\mathrm{diag}(W^T W) &:\quad \text{The diagonal entries of } W^T W \text{ (representing the squared } \ell_2\text{-norms of each column of } W\text{), i.e., Weight energy concentration.}
\end{aligned}
$$

$$W = W\tilde{D}; \quad H = \tilde{D}^{-1}H\tilde{D}^{-1}$$

$$
\small
\begin{aligned}
W &:\quad \text{The weight matrix } (\in \mathbb{R}^{m \times n}), \text{ updated via right-multiplication to scale its columns.} \\
H &:\quad \text{The proxy Hessian matrix } (\in \mathbb{R}^{n \times n}), \text{ symmetrically inverse-scaled to preserve the layer output } Wx. \\
\tilde{D} &:\quad \text{The } n \times n \text{ diagonal rescaling matrix that balances magnitude disparities between } W \text{ and } H. \\
\tilde{D}^{-1} &:\quad \text{The inverse of the diagonal rescaling matrix } \tilde{D}.
\end{aligned}
$$

The $W$ and $H$ matrix incoherence is then executed:  

$$W = UWV^T; \quad H = VHV^T$$

$$
\small
\begin{aligned}
W &:\quad \text{The weight matrix } (\in \mathbb{R}^{m \times n}), \text{ transformed into an incoherent space via left and right orthogonal rotations.} \\
H &:\quad \text{The proxy Hessian matrix } (\in \mathbb{R}^{n \times n}), \text{ conjugated by } V \text{ to become incoherent and preserve } Wx. \\
U &:\quad \text{A random two-factor orthogonal matrix } (\in \mathbb{R}^{m \times m}) \text{ applied to the output dimension.} \\
V &:\quad \text{A random two-factor orthogonal matrix } (\in \mathbb{R}^{n \times n}) \text{ applied to the input dimension.}
\end{aligned}
$$

Lastly, to ensure $W$ in its current incoherence space matches to those in its original weight space, $W$ is scaled by its frobenius norm and its values are clampped within the allowable bit width based on its target quantization bit width.
  
$$s = \rho (\frac{\|W\|_F}{\sqrt{mn}}); \quad W = \frac{1}{2}\left(\frac{1}{s}W + 1\right)$$

$$W = \mathrm{clamp}\left(W * (2^b - 1), 0, 2^b - 1\right)$$

$$
\small
\begin{aligned}
s &:\quad \text{The quantization scale factor determined by the root-mean-square magnitude of } W \text{ and } \rho. \\
\rho &:\quad \text{A positive hyperparameter } (\in \mathbb{R}_+) \text{ controlling the clipping/quantization range.} \\
\|W\|_F &:\quad \text{The Frobenius norm of the transformed weight matrix } W. \\
m, n &:\quad \text{The number of rows (output dimension) and columns (input dimension) of } W. \\
b &:\quad \text{The target quantization bit-width } (\in \mathbb{N}) \text{ (e.g., } b = 2\text{).} \\
\mathrm{clamp}(\cdot, 0, 2^b - 1) &:\quad \text{The element-wise clipping function restricting scaled weights to the integer grid } [0, 2^b - 1].
\end{aligned}
$$

The artifacts of Incoherence preprocessing are the incoherent $W$ and $H$, Frobenius scale factor $s$ and Diagonal scaling factor $\tilde{D}$.

## QuIP LDL Quantization
The incoherent $H$ undergoes LDL decomposition, i.e. decomposing its off-diagonal (left upper triangle) and diagonal from the matrix.

$$H = (\grave{U} + I)D(\grave{U} + I)^T$$

$$
\small
\begin{aligned}
H &:\quad \text{The LDL decomposed proxy Hessian matrix } (\in \mathbb{R}^{n \times n}). \\
\grave{U} &:\quad \text{A strictly upper-triangular matrix } (\in \mathbb{R}^{n \times n}) \text{ providing optimal linear error feedback.} \\
I &:\quad \text{The } n \times n \text{ identity matrix (making } \grave{U} + I \text{ upper unit triangular).} \\
D &:\quad \text{A non-negative diagonal matrix } (\in \mathbb{R}^{n \times n}) \text{ from the LDL decomposition.}
\end{aligned}
$$

whereby $\grave{U}$ and $D$ are computed as follows to get the reconstructed proxy hessian matrix:

**Upper Triangular Matrix $U$**

$$
U_{ij} = \begin{cases}
\displaystyle\frac{1}{D_{jj}} \left(H_{ij} - \sum_{k=j+1}^{n} U_{ik} D_{kk} U_{jk}\right), & i < j \quad \text{(above the diagonal)} \\\\[10pt]
1, & i = j \quad \text{(diagonal)} \\\\[6pt]
0, & i > j \quad \text{(below the diagonal)}
\end{cases}
$$

**Diagonal Matrix $D$**

$$
D_{ij} = \begin{cases}
0, & i < j \quad \text{(above the diagonal)} \\\\[6pt]
\displaystyle H_{jj} - \sum_{k=j+1}^{n} U_{jk}^2 D_{kk}, & i = j \quad \text{(diagonal)} \\\\[10pt]
0, & i > j \quad \text{(below the diagonal)}
\end{cases}
$$

**Reconstructed Matrix $H = UDU^T$**

$$
H_{ij} = \begin{cases}
\displaystyle\sum_{k=j}^{n} U_{ik} D_{kk} U_{jk}, & i < j \quad \text{(above the diagonal)} \\\\[10pt]
\displaystyle D_{ii} + \sum_{k=i+1}^{n} U_{ik}^2 D_{kk}, & i = j \quad \text{(diagonal)} \\\\[10pt]
\displaystyle\sum_{k=i}^{n} U_{ik} D_{kk} U_{jk}, & i > j \quad \text{(below the diagonal)}
\end{cases}
$$

$$\begin{aligned}
U_{ij} &: \text{The } (i, j)\text{-th entry of } U \text{ (captures normalized linear dependencies between features } i \text{ and } j\text{).} \\
D_{ij} &: \text{The } (i, j)\text{-th entry of } D \text{ (non-zero only when } i = j\text{).} \\
i, j, k &: \text{Matrix row, column, and summation indices } (\in \{1, \dots, n\}\text{).}
\end{aligned}$$

Upon LDL decomposition of proxy Hessian matrix, LDLQ iteratively quantizes the weight matrix by the column axis. In each column $k$, adaptive rounding adjusts $W_k$ using a linear feedback combination from the accumulated quantization errors across columns 1 to $k-1$, scaled by $\grave{U_k}$ from the LDL decomposed $H$. 

$$\hat{W}_k = \mathrm{clamp}\left(\mathcal{Q}\left(W_k + (W - \hat{W})\grave{U}_k\right), 0, 2^b - 1\right)$$

$$
\small
\begin{aligned}
\hat{W}_k &:\quad \text{The } k\text{-th column of the quantized weight matrix } \hat{W} \text{ } (\in \mathbb{R}^{m \times n}). \\
W_k &:\quad \text{The } k\text{-th column of the pre-processed weight matrix } W \text{ } (\in \mathbb{R}^{m \times n}). \\
W - \hat{W} &:\quad \text{The residual quantization error matrix from previously quantized columns } 1 \text{ to } k-1. \\
\grave{U}_k &:\quad \text{The } k\text{-th column of the strictly upper-triangular feedback matrix } \grave{U} \in \mathbb{R}^{n \times n} \text{ from the LDL proxy Hessian. }. \\
\mathcal{Q}(\cdot) &:\quad \text{The rounding subroutine } (\in \{\text{Nearest}, \text{Stochastic}\}) \text{ mapping values to integers.} \\
\mathrm{clamp}(\cdot, 0, 2^b - 1) &:\quad \text{The element-wise clipping function bounding quantized weights to the } b\text{-bit integer grid } [0, 2^b - 1].
\end{aligned}
$$

As LDL quantization occurs in an incoherent basis where the energy and curvature spreads uniformly such that no single coordinate carries extreme outliers that increase quantization step size or leads to large rounding error, suppressing the overall layer quantization error.

## Incoherent post processing
The LDL-quantized weights in the incoherent space is reverted back to its original vector space scale via reverting the frobenius scaling, incoherence and diagonal rescaling step made in the preprocessing step:

$$W = s * \left(\left(W / (2^b - 1)\right) * 2 - 1\right)$$
$$W = U^T W V; \quad H = V^T H V$$
$$W = W \tilde{D}^{-1}$$

$$
\small
\begin{aligned}
W &:\quad \text{The quantized weight matrix } (\in [0, 2^b - 1]^{m \times n}), \text{ dequantized and transformed back to its original space.} \\
H &:\quad \text{The proxy Hessian matrix } (\in \mathbb{R}^{n \times n}), \text{ restored to its pre-incoherence basis via } V^T H V. \\
s &:\quad \text{The quantization scale factor } (\in \mathbb{R}) \text{ computed during pre-processing.} \\
b &:\quad \text{The target quantization bit-width } (\in \mathbb{N}). \\
U, V &:\quad \text{The same seeded random two-factor orthogonal matrices } (\in \mathbb{R}^{m \times m}, \mathbb{R}^{n \times n}) \text{ used to revert incoherence.} \\
\tilde{D}^{-1} &:\quad \text{The inverse of the diagonal rescaling matrix } \tilde{D} \text{ } (\in \mathbb{R}^{n \times n}), \text{ used to revert the initial column scaling.}
\end{aligned}
$$

## Greedy Local Search
Greedy local search is a monotonic descent and fine-tuning-free method used after the initial LDLQ phase. It attends to a single quantized weight $W_{ij}$ at a time while freezing the rest to find a replacement candidate value from the discrete $b$-bit integer grid $z \in {0, 1, \dots, 2^b - 1}$ that strictly reduces the layer reconstruction loss $\ell(\hat{W})$. 

$$
\hat{W}_{ij} \leftarrow \arg\min_{z \in \{0, 1, \dots, 2^b - 1\}} \ell\left(\hat{W} - e_i e_j^T \hat{W}_{ij} + e_i e_j^T z\right)
$$

$$
\begin{aligned} 
\hat{W}_{ij} &: \text{The quantized weight at row } i, \text{ column } j \text{ (the single entry being updated).} \\ 
e_i e_j^T &: \text{The rank-one position i,j selector matrix (all zeros except for a single } 1 \text{ at position } (i, j)\text{).} \\ 
z &: \text{The candidate integer value selected from the discrete {b}-bits grid.} \\
\arg\min_{z \in \{0, 1, \dots, 2^b - 1\}} &: \text{The grid-search operator (evaluates all valid } b\text{-bit integers, e.g., } \{0, 1, 2, 3\} \text{ for 2-bit, to minimize } \ell\text{).} \\ 
\ell(\cdot) &: \text{The layer proxy reconstruction loss, defined as } \mathrm{tr}\left((\hat{W} - W)H(\hat{W} - W)^T\right)\text{.} 
\end{aligned}
$$

This method leverages the fact that downstream quantization errors of deeper columns $j+1:n$ are known from the first LDL, thus, revisiting the current column $j$ and updating its quantized weights $\hat{W}_{ij}$ is an act of reacting to its actual realized quantization error, with the intention of further suppressing the overall reconstruction loss.

# QUIP Sharp (QuIP#)
QuIP# retains the exact 3-stage pipeline of QuIP but reduces the time complexity of incoherence rotations via Randomized Hadamard Transforms (RHT) computed with Fast Walsh-Hadamard (FWT) and further minimize quantization error at extremely low-bit-widths by maximizing sphere packing in high-dimensional space using 8D vector quantization via $E_8$ lattices.

## Fast Incoherence with FWT-computed RHT
Vanilla QuIP achieves incoherence by multiplying large weights and activations by dense or Kronecker products of orthogonal matrices, both with inference time complexity of $O(n^2)$ to $O(n^\frac{3}{2})$ respectively.

QuIP# replaces these dense floating-point matrices with RHT which pairs a $\frac{1}{\sqrt{n}}$-normalized Sylvester Hadamard matrix ($\in {-1, 1}$) computed on-the-fly and a random diagonal sign matrix $D$ to apply an incoherent orthogonal transformation implicitly via FWHT to both the weights and proxy hessian matrix. 

$$U = \frac{1}{\sqrt{n}} H_n D$$

$$
\small
\begin{aligned}
H_n &: \text{The } n \times n \text{ Sylvester Hadamard matrix populated entirely with } +1 \text{ and } -1\text{.} \\
D &: \text{A random diagonal sign matrix } \mathrm{diag}(d_1, \dots, d_n) \text{ where } d_i \in \{-1, +1\} \text{ (injects randomness so structured inputs cannot align with } H_n\text{).} \\ 
\frac{1}{\sqrt{n}} &: \text{The normalization factor ensuring } U \text{ remains strictly orthogonal } (U^T U = I_n)\text{.} 
\end{aligned}
\small
$$

FWHT is a divide-and-conquer algorithm used in recursively decomposing input vector $x$ into $\frac{n}{2}$ and an $n \times n$ Sylvester Hadamard matrix into four equal $\frac{n}{2}\times\frac{n}{2}$ quadrants (only flip the sign of the bottom-right):

$$
\begin{bmatrix}
H_{n/2} & H_{n/2} \cr H_{n/2} & -H_{n/2} 
\end{bmatrix}
$$ 

The transformation applies $D$ on the weight and proxy hessian matrix first before performing RHT transformation with a "butterfly-like" effect due to the recursive splitting and combination of crisscrossing additions and subtractions $x_{top} + x_{bottom}$ and $x_{top} - x_{bottom}$. This intersecting data-flow lines visually resemble the butterfly wings. 

$$H_n x = \begin{bmatrix} H_{n/2} & H_{n/2} \cr H_{n/2} & -H_{n/2} \end{bmatrix} \begin{bmatrix} x_{\text{top}} \cr x_{\text{bottom}} \end{bmatrix} = \begin{bmatrix} H_{n/2} x_{\text{top}} + H_{n/2} x_{\text{bottom}} \cr H_{n/2} x_{\text{top}} - H_{n/2} x_{\text{bottom}} \end{bmatrix} = \begin{bmatrix} H_{n/2}(x_{\text{top}} + x_{\text{bottom}}) \cr H_{n/2}(x_{\text{top}} - x_{\text{bottom}}) \end{bmatrix}$$

$$
\small
\begin{aligned}
H_n &: \text{The } n \times n \text{ Sylvester Hadamard matrix (constructed recursively from four } \tfrac{n}{2} \times \tfrac{n}{2} \text{ quadrants).} \cr
H_{\frac{n}{2}} &: \text{The } \tfrac{n}{2} \times \tfrac{n}{2} \text{ half-sized Sylvester Hadamard matrix (identical across all four quadrants, negated in the bottom-right).} \cr
x &: \text{The } n\text{-dimensional input vector } (\in \mathbb{R}^n\text{, split vertically into two equal halves).} \cr
x_{\text{top}} &: \text{The upper } \tfrac{n}{2}\text{-dimensional sub-vector of } x \space (\in \mathbb{R}^{n/2}\text{, covering indices } 1 \text{ to } \tfrac{n}{2}\text{).} \cr
x_{\text{bottom}} &: \text{The lower } \tfrac{n}{2}\text{-dimensional sub-vector of } x \space (\in \mathbb{R}^{n/2}\text{, covering indices } \tfrac{n}{2} + 1 \text{ to } n\text{).}
\end{aligned}
$$

As manifested in the formula, the computation changed from $\sqrt n \times \sqrt n$ to addition and subtraction of input vectors before a single multiplication with $H_{\frac{n}{2}}$. Therefore, the computational complexity reduced from  $nO(n^2)$ and $nO(n^\frac{3}{2})$ to $O(n \log_2 n)$:

Given $T(n)$ as the total number of scalar addition and subtraction is required for computing $H_nx$,

$$
T(n) = \begin{cases}
0, & n = 1 \quad \text{(base case: } H_1 = [1]\text{)} \\\\[8pt]
2\,T\left(\displaystyle\frac{n}{2}\right) + n, & n = 2^m,\; m \ge 1 \quad \text{(recursive butterfly step)}
\end{cases}
$$

Iterative Unrolling of $T(n)$:

$$
\begin{aligned}
T(n) &= 2\,T\left(\frac{n}{2}\right) + n \\\\[6pt]
&= 2\left[2\,T\left(\frac{n}{4}\right) + \frac{n}{2}\right] + n = 4\,T\left(\frac{n}{4}\right) + 2n \\\\
&\quad\vdots \\\\
&= 2^k\,T\left(\frac{n}{2^k}\right) + k\,n
\end{aligned}
$$

Setting the base-case termination condition $\dfrac{n}{2^k} = 1 \implies k = \log_2 n$ yields:

$$T(n) = n\,T(1) + n \log_2 n = n \log_2 n \in O(n \log_2 n)$$

## 8D Vector Quantization with $E_8$ Gosset Lattice (BlockLDLQ)
QuIP rounds weights one at a time and map it to a 1D scalar integer grid which ignores the ball-shaped Gaussian distribution and produces a set of representable weight vectors in a hypercube shape rather than a ball, leaving large corners of empty spaces and incurs high rounding error at extreme bit-widths.

To maximize utilisation of the quantization space provided by the target bit-width, QuIP# replaces the 1D scalar quantization with 8D vector quantization (VQ) over the $E_8$ lattice - sphere packing in 8-bit dimensional space along with a 2-bit E8P Codebook. Firstly, it groups 8 consecutive weights into a single 8D vector and map it to the nearest lattice point in the E8 lattice space. $E_8$ lattice is the union of 2 disjoint 8D sets whose coordinates sum to an even integer: all-integer vectors ($D_8$) and all-half-integer vectors ($D_8 + \frac{1}{2}$):

$$
E_8 = D_8 \quad\cup\quad \left(D_8 + \frac{1}{2}\mathbf{1}\right), \qquad D_8 = \left\lbrace v \in \mathbb{Z}^8 \quad\middle\vert\quad \sum_{i=1}^{8} v_i \text{ is even} \right\rbrace
$$

$$\begin{aligned} 
E_8 &: \text{The 8-dimensional Gosset lattice formed by uniting two disjoint cosets.} \\ 
D_8 &: \text{The 8-dimensional checkerboard integer lattice (the set of all-integer vectors } v \in \mathbb{Z}^8 \text{ whose coordinates sum to an even integer).} \\
D_8 + \tfrac{1}{2}\mathbf{1} &: \text{The shifted half-integer coset (adds } 0.5 \text{ to every coordinate of } D_8\text{, yielding vectors in } (\mathbb{Z} + \tfrac{1}{2})^8 \text{ with an even coordinate sum).} \\
\mathbf{1} &: \text{The 8-dimensional all-ones vector } (1, 1, 1, 1, 1, 1, 1, 1)^T \in \mathbb{R}^8\text{.} \\
v &: \text{An 8-dimensional integer vector } (v_1, \dots, v_8)^T \in \mathbb{Z}^8 \text{ subject to the even-parity constraint } \sum_{i=1}^{8} v_i \equiv 0 \pmod 2\text{.} \end{aligned}$$

In vector quantization, at a target bitrate of $k = 2$ bits per weight over a $d$ dimensional vector, a naive codebook must store $2^{k * d} = 2^{2*8} = 2^{16} = 65, 536$ lattice points. With the 2-bit 8-dimensional E8P codebook, while the total representable lattice points remains at 65, 536, it only uses the first $2^8-\text{entry}$ as the base lattice table lookup for a codebook index while the remaining 8 bits encode the parity-bits, i.e. coordinate signs and global sign-flip/ $\pm 0.25$ shift symmetry. 
* The optimal codebook index for a given vector weight, $W$ is found through the nearest neighbour search between the 8-weight vector and the lattice points (65, 536 candidates) in the E8P space, with the Euclidean distance $\Vert{}w - \hat{v}\Vert{}_2$ as the objective function.
* Out of the 8 bits encoding the sign encoding, 7 bits acts as independent sign flips on the first 7 coordinates with the 8th coordinate's sign automatically inferred from the parity of those 7 flips and the base vector $s$ to preserve $\hat D_8$ parity while the last 1-bit store whether to apply +0.25 or -0.25 shift across all entries, mapping them to either one of the 2 disjoint cosets of $E_8 + \frac{1}{4}$.
* A 0.25 shift across $E_8$ shifts both the $\hat D_8$ and the half-interger $(\hat D_8 + \frac{1}{2})$ into multiples of 0.25. This ensures zeros are eliminated from the integer coset and no signs are wasted on +0s and -0s, preserving a clean mapping of every 8-bit sign mask and a distinct lattice point: $$E_8 - \frac{1}{4} = \left(\hat{D}_8 - \frac{1}{4}\right) \cup \left(\hat{D}_8 + \frac{1}{2} - \frac{1}{4}\right) = \left(\hat{D}_8 - \frac{1}{4}\right) \cup \left(\hat{D}_8 + \frac{1}{4}\right)$$

At 2 bits per weight, the output of Block LDLQ for each 8-weight vector is a single 16-bit codeword, packing an 8-bit codebook index, 7 coordinate sign bits, and a 1-bit $\pm 0.25$ shift.

## Efficient BlockLDLQ with Randomized Vector Quantization
As each $k \cdot d$-bit codeword maps 1-to-1 to a distinct lattice point, increasing the target bitrate $k$ even at the same weight vector dimension $d$ increases the per-vector bit allocation linearly ($k \cdot d$ bits) but exponentially increases the total representable lattice points and exploding the lattice lookup table size required to store the codebook. QuIP# makes quantizing to a higher-bit-width without increasing the total representable lattice points possible via Residual Vector Quantization (RVQ).

RVQ quantizes a weight vector to $p$ bits using a set $q$ of $q_i$-bit codebooks ($p = \sum_{0 \le i < \vert{}q\vert{}} q_i$) by repeatedly quantizing the quantization residual to achieve a higher bitrates without expanding the codebook's lattice point count or lookup table size:

$$
\mathrm{RVQ}(x, p, q) = \sum_{0 \le i < |q|} \delta_i, \quad \text{where} \quad p = \sum_{0 \le i < |q|} q_i
$$

$$
\delta_i = Q_{q_i}\left(\left(x - \sum_{0 \le j < i} \delta_j\right) / s_i\right) \cdot s_i
$$

$$
\small
\begin{aligned}
x &: \text{Input vector to be quantized.} \\
p &: \text{Total target bitrate (in bits) across all stages, satisfying } p = \sum_{0 \le i < \lvert q \rvert} q_i\text{.} \\
q &: \text{Set of } q_i\text{-bit codebooks used across the quantization stages, where } \lvert q \rvert \text{ is the total number of stages.} \\
q_i &: \text{Bitrate (in bits) of the codebook used at stage } i\text{.} \\
\delta_i &: \text{Quantized residual vector produced at stage } i\text{.} \\
x - \sum_{0 \le j < i} \delta_j &: \text{Remaining quantization residual left over after summing the outputs of all preceding stages } 0 \le j < i\text{.} \\
Q_{q_i}(\cdot) &: \text{Quantization operator that maps a scaled residual onto a } q_i\text{-bit lattice codebook.} \\
s_i \in \mathbb{R} &: \text{Real-valued scalar scaling factor at stage } i \text{ used to divide the residual before codebook quantization and rescale the quantized vector afterward.}
\end{aligned}
\small
$$

**Examples of BlockLDLQ under Higher-Bitrate Configurations:**
* **4-bit quantization ($p = 4$):** Applies RVQ across two stages using the 2-bit E8P codebook twice ($q_0 = 2, q_1 = 2$).
* **3-bit quantization ($p = 3$):** Applies RVQ using the 2-bit E8P codebook ($q_0 = 2$) followed by a 1-bit $E_8$ codebook ($q_1 = 1$, composed of the elements of $E_8$ with norm $\le 2$ plus 15 elements of $E_8$ with norm $4$).