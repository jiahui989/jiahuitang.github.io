# Backstory of LegacyQuant, KQuant, IQuant
Early naive quantization techniques quantizes weights to lower precision bits using quantization parameters that blanket over the entire weight tensor, which easily cause accuracy degradation which worsen in the presence of outliers. Several quantization scale granularities with higher refinement were introduced to address per-tensor downside, with one of them being per group quantization.

Per-group (block-wise) quantization granularity groups a subset of weights together as a subvector that shares the same quantization parameters - a refined approach compared to per-tensor. With the following formulae in calculating the metadata memory overhead introduced by per group quantization:

$$\text{Total Effective bits per Weights }(bpw)=b_{w}+\frac{b_{s}+z\cdot b_{z}}{B}$$

$$\Delta VRAM_{\%} = \left( \frac{b_{s} + z \cdot b_{z}}{B \cdot b_{w}} \right) \times 100\%$$

$$
\begin{aligned}
&\text{\small{\textbf{Variable Legend:}}} \\
&\text{\small{$bpw \quad :$ Total effective bits per weight.}} \\
&\text{\small{$b_{w} \quad :$ Base bit-width of the quantized weights (e.g., 4 for INT4, 8 for INT8).}} \\
&\text{\small{$B \quad :$ Block size / group size (e.g., 32, 64, 128).}} \\
&\text{\small{$b_{s} \quad :$ Bit-width of the scale parameter (typically 16 for FP16 or BF16).}} \\
&\text{\small{$z \quad :$ Binary flag for zero-point ($z = 1$ if asymmetric, $z = 0$ if symmetric).}} \\
&\text{\small{$b_{z} \quad :$ Bit-width of the zero-point parameter (typically equal to $b_{w}$ if packed, or 16 if float).}} \\
&\text{\small{$\Delta VRAM_{\%} :$ Percentage increase in VRAM footprint relative to unquantized base weight storage.}}
\end{aligned}
$$

Given a block with 32 weights, symmetrically quantizing it resulted in bits-per-weight (bpw) and additional HBM/VRAM overhead:

$$\begin{aligned}
&bpw_{B=32} = 4 + \frac{16 + 0 \cdot 4}{32} = 4 + \frac{16}{32} = 4.5 \text{ bits per weight} \\
&\Delta VRAM_{\% (B=32)} = \left( \frac{16 + 0 \cdot 4}{32 \cdot 4} \right) \times 100\% = \frac{16}{128} \times 100\% = \mathbf{12.50\%} \\[1.5em]
\end{aligned}$$

While the bpw and percentage of VRAM overhead stays constant at 4.5bpw and 12.50% respectively, the absolute VRAM required scales linearly with the total number of weight groups formed from the model. Consequently, quantizing larger models consumes more VRAM just for its quantization parameters, proved by the following relationship between number of weights and bpw:

$$
\begin{aligned}
\text{Total Bits} &= \underbrace{(N \times b_{w})}_{\text{Base Weight Bits}} + \underbrace{\left(\frac{N}{B}\right) \times (b_{s} + z \cdot b_{z})}_{\text{Metadata Bits for all Groups}} \\
&= N \times \left(b_{w} + \frac{b_{s} + z \cdot b_{z}}{B}\right) \\
&= N \times bpw
\end{aligned}
$$

While standard group quantization reduces the base weight size, it adds significant memory cost hidden behind the quantization metadata. To break this limitation, K-quant introduces a 2 level hierarchy quantization layout that shrinks metadata memory demands, and pair with mixed precision quantization to maximize model compression, improving model hostability on consumer-grade devices.

# K-Quantization (K-Quant)
K-Quant firstly creates partitions of superblocks, each containing $N$ weights / elements. Within each superblock, further partitioning occurs to create subblocks of size $B$ with each has $\frac{N}{B}$ weights. Each subblocks uses a 1D grid search approach that loops over an empirical range of integer multiplier $si$ to the scale factor that minimizes the least squares between full-precision weights and dequantized quantized weights for the subblock instead of the naive and prone-to-outliers approach.

Naive Baseline Scale Formula
$$s_{\text{naive}} = \frac{\max(\vert{}x\vert{})}{Q_{\max}}$$

Candidate Scale Search Formula
$$s_{\text{candidate}} = s_{\text{base}} \times \left(1 + \text{is} \cdot \Delta\right)$$

Simulated Quantization Formula
$$q_i = \text{clamp}\left(\text{round}\left(\frac{x_i - m_j}{s_{\text{candidate}}}\right)\right)$$

Simulated Dequantization (Reconstruction) Formula
$$\hat{x}_i = q_i \cdot s_{\text{candidate}} + m_j$$

Sub-block Sum of Squared Errors (SSE) Formula
$$
E = \begin{cases}
\displaystyle\sum_{i=0}^{N-1} (x_i - \hat{x}_i)^2, & \text{when importance matrix is absent } (I_i = 1) \\[8pt]
\displaystyle\sum_{i=0}^{N-1} I_i \cdot (x_i - \hat{x}_i)^2, & \text{when importance matrix, IMatrix is present}
\end{cases}
$$

Following the selection of optimal subblock parameters $(s_{j}, m_{j})$, the master scale factors and minimum for superblock are derived by normalizing the maximum sub-block scale and minimum across all sub-blocks by the maximum representable integer or target metadata precision, $Q_{meta}$.

$$d = \frac{\max_{j}(s_j)}{Q_{\text{meta}}}, \qquad d_{\min} = \frac{\max_{j}(m_j)}{Q_{\text{meta}}}$$

<details style="border: 1px solid #e1e4e8; border-radius: 6px; padding: 12px 16px; background-color: #fafbfc; margin: 20px 0;">
  <summary style="font-weight: 600; cursor: pointer; color: #7e7e7e; outline: none; user-select: none;">Proof</summary>
  <div style="margin-top: 12px; padding-top: 12px; border-top: 1px solid #e1e4e8; color: #24292e;">


For any sub-block $j$, the local scale $s_j$ and minimum $m_j$ are non-negative real values bounded by the superblock maximum:

$$0 \le s_j \le \max_j(s_j), \qquad 0 \le m_j \le \max_j(m_j)$$

Substituting the definition of $d$ into the sub-block scale quantization step yields:
$$\frac{s_j}{d} = \frac{s_j}{\frac{\max_j(s_j)}{Q_{\text{meta}}}} = \left( \frac{s_j}{\max_j(s_j)} \right) \cdot Q_{\text{meta}}$$

Since the normalized ratio satisfies $0 \le \frac{s_j}{\max_j(s_j)} \le 1.0$, multiplying by $Q_{\text{meta}}$ scales the domain strictly to:
$$0 \le \frac{s_j}{d} \le Q_{\text{meta}}$$

Applying the integer rounding operator yields:
$$\text{sc}_j = \text{round}\left(\frac{s_j}{d}\right) \in \{0, 1, \dots, Q_{\text{meta}}\}$$

The identical derivation applies to $d_{\min}$, proving that $\text{min}_j = \text{round}\left(\frac{m_j}{d_{\min}}\right) \in \{0, 1, \dots, Q_{\text{meta}}\}$. Thus, all sub-block metadata codes are guaranteed to fit within the target bit-width capacity without integer overflow. 
    </div>
</details>

To minimize memory overhead of storing full-precision quantization metadata ($s_j, m_j$) for each subblock i.e. local parameters are doubled-quantized into low precision bits (typically at 4 to 6 bits). Dividing local parameters by its respective master factor maps them into normalized step offsets relative to the superblock maximum:
$$\text{s}_j, \text{min}_j \in [0, Q_{\text{meta}}]$$

$$
\text{sc}_j = \text{round}\left( \frac{s_j}{d} \right), \qquad \text{min}_j = \text{round}\left( \frac{m_j}{d_{\min}} \right)
$$

Then, weight quantization proceeds with

<div style="overflow-x: auto; margin-bottom: 20px;">

$$q_i = \text{clamp}\left( \text{round}\left( (w_i - m_j) \cdot \text{iscale}_j \right) \right)$$
$$
\small
\begin{aligned}
(w_{i} - m_{i}) &\quad\text{-- The offset that balances the individual weight relative to its subblock baseline.} \\
iscale_{j} &\quad\text{-- The pre-calculated inverse scale factor } \left(\frac{1}{s_j}\right) \text{ that replaces slow division with fast FMA/FMS operations.}
\end{aligned}
$$

</div>

All quantization parameters and quantized weights are saved. During online inference, the reconstructed floating-point scale and offset are applied during the linear transformation:

$$w_{i,j} = \underbrace{(d \cdot d_i)}_{\text{Reconstructed Scale } S_i} \cdot \, q_{i,j} \; - \; \underbrace{(m \cdot m_i)}_{\text{Reconstructed Min } M_i}$$

$$S_{j} = \left(\frac{\max_{j}(d_j)}{\text{master\_divisor}}\right) \cdot \text{round}\left(\frac{d_j}{d}\right) = \frac{\max_{j}(d_j) \cdot \text{round}\left(\frac{d_j}{d}\right)}{\text{master\_divisor}}$$

$$M_j = \left(\frac{\max_{j}(m_j)}{\text{master\_divisor}}\right) \cdot \text{round}\left(\frac{m_j}{d_{\min}}\right) = \frac{\max_{j}(m_j) \cdot \text{round}\left(\frac{m_j}{d_{\min}}\right)}{\text{master\_divisor}}$$

<small>

Note: $d_{j}$, $m_{j}$, $d$, $m$ are calculated and saved during the quantization process. 
</small>

With KQuant successfully minimize the memory overhead of quantization metadata via hierarchical quantization of scaling factor and minimum, they fall short in extreme quantization regimes (down to 2 to 3 bit). Its uniform scalar affine quantization forces high precision weight space into a narrow 4-level linear grid, failing to represent fine-grained variance. Moreover, prominent outliers further stretches the quantization step size, making non-outliers weights indistinguishable as they're mapped into limited bins and increases quantization error. To address the loss of representation capacity and sensitivity to outliers from ultra-low-bit scalar quantization, Importance-Matrix Quantization (I-Quants) introduces vector quantization to bypass fixed grid with orthogonal axes in scalar quantization and activation-derived importance matrix (IMatrix) to weight quantization errors based on tensor impact.

# Importance Matrix Quantization (I-Quants)
Vector quantization works by mapping block of weights (grouped) to entries in a preoptimized codebooks to maintain joint distribution and spatial correlations between adjacent weights. In scalar quantization, all weights within each group are treated independently and quantizing them into 2 bit means the outliers present would stretch the overall linear scale, forcing non-outliers to collapse into narrow number of bins, destroying their representation and possibly losing useful information. Besides, treating weights independently failed to capture the joint correlation between neighbouring weights.

Vector quantization treats the grouped weights as a single unique representation, providing the freedom to represent the group in an $n$-dimensional space. By pooling the bit-budget across the vector instead of splitting them across the number of weights available in the group, it improves the representation capacity via a non-linear multi-dimensional fashion e.g. sphere packing and lattice quantization (e.g. D4, E8). However, lattices are rigid and immutable grids with integer coordinates, unlike raw weights that are tiny decimals. Naive rounding to nearest integer to the vector of tiny decimals would collapse tiny decimals to the same integer bin, causing massive quantization error. To bridge this dimensional gap, a scale factor $d$ is required to project tiny decimals to the scale of the lattice's integer representation.

The optimal scale factor that minimizes the reconstruction error of full-precision and quantized weights depends on the selected lattice coordinates. However, without knowing the exact lattice coordinates that best represent the weights, it is hard to determine the best scaling to use in reducing reconstruction error. To break this circular dependency, a Lattice Search Loop is used during quantization phase, backed by grid searching to simultaneously find the optimal scale factor $d$ and lattice coordinates $l_i$ pair that resulted in the least weighted mean square error (WMSE). It iterates over a unique set of possible $d$ values and normalizes the weight, making weights to be in the lattice's dimension. Conway-Sloane algorithm searches the closest lattice coordinates relative to the weight vector and at the same time, dynamically fixes any parity constraints introduced by different lattices (D4 and E8 demands sum of all coordinates must be an even number; E8 must either be an integer or half-integer).

<div style="overflow-x: auto; margin-bottom: 20px;">

$$
\begin{array}{r|ccc}
\text{\bf Y-Axis} \\
2.0 & \bullet \text{ (2,2) [Black]} & \cdots\cdots\cdots\cdots & \circ \text{ (3,2) [White]} \\
& \vdots & & \vdots \\
\color{blue}{1.1} & \vdots & \color{blue}{\mathbf{W}(2.4, 1.1)} & \vdots \\
& \color{red}{\text{\scriptsize Error = 0.4}} \swarrow & & \searrow \color{green}{\text{\scriptsize Error = 0.64}} \\
1.0 & \circ \text{ } \mathbf{f}(2,1) \text{ \color{red}{[White]}} & \cdots\cdots\cdots\cdots & \bullet \text{ } \mathbf{g}(3,1) \text{ \color{green}{[ALLOWED!]}} \\
& \text{\scriptsize [Forbidden]} & & \text{\scriptsize [Black Grid Point]} \\
\hline
& 2.0 & \color{blue}{2.4} & 3.0 & \text{\bf X-Axis}
\end{array}
$$
</div>

Based on the selected lattice coordinates, its relative optimal scale factor $d$ is calculated as:
$$
d = \begin{cases} 
\displaystyle \frac{\sum (W_i \cdot l_i)}{\sum (l_i^2)} & \text{Without Importance Matrix (Uniform Weights)} \\[2ex]
\displaystyle \frac{\sum (I_i \cdot W_i \cdot l_i)}{\sum (I_i \cdot l_i^2)} & \text{With Importance Matrix (\textit{imatrix})}
\end{cases}
$$

With the optimal scale factor $d$ and lattice coordinate $l_i$ where i is the block index, the quantized representation of vector weights are calculated as follows: 

$$
\hat{\mathbf{W}}_i =
d \cdot \Big( \text{sign}(\mathbf{b}_i) \odot \mathbf{c}_{\text{idx}} \Big) \quad \text{where } \mathbf{c}_{\text{idx}} \in \{\mathbb{D}_4, \mathbb{E}_8\}
$$
<div style="overflow-x: auto; margin-bottom: 20px;">

$$
\small
\begin{aligned}
\mathbf{\hat{W}}_i &\quad\text{-- The reconstructed floating-point weight vector for block } i \text{, inflated on the fly in registers.} \\
d &\quad\text{-- The optimized block-level scaling factor obtained during the quantization grid search.} \\
\mathbf{b}_i &\quad\text{-- The raw, packed sign bitmask stream stored directly on disk.} \\
\text{sign}(\mathbf{b}_i) &\quad\text{-- The vector of directional polarities } (+1 \text{ or } -1) \text{ unpacked from the bitmask string.} \\
\mathbf{c}_{\text{idx}} &\quad\text{-- The absolute reference coordinate vector fetched from the static grid using index bits.} \\
\odot &\quad\text{-- The element-wise Hadamard product matching signs to their absolute coordinate positions.} \\
\{\mathbb{D}_4, \mathbb{E}_8\} &\quad\text{-- The underlying, rigid geometric lattice domains defining the codebook shapes.}
\end{aligned}
$$
</div>

This architecture differs from traditional quantization techniques which downscale existing full-precision weights to the targetted lower-bits and saving the quantization parameters for dequantization weights before linear transformation. It structurally becomes a multi-component tensor payload containing a **hardcoded codebook index / grid indices** that points to the optimal lattice coordinate / geometrical pattern, a **sign bitmask** dictating the sign of each value in the lattice coordinate and **scale factor** for scaling the lattice coordinates to their true FP values. 

Lastly, the reconstruction error between the full-precision weight and dequantized quantized weights are calculated as follows:

$$\text{Loss}_{\text{WMSE}} =
\sum_{i} I_i \cdot \big( W_i - \hat{\mathbf{W}}_i \big)^2 \quad \text{where } \hat{\mathbf{W}}_i = d \cdot \Big( \text{sign}(\mathbf{b}_i) \odot \mathbf{c}_{\text{idx}} \Big)$$

During quantization phase, this evaluation loop repeats across a dense grid of candidate scale factor $d$ for each vector weight block. Once the $d$ and $l_i$ that resulted in the least WMSE is found, the optimal scale factor, grid index, and sign bitmask combination are written to disk and the unquantized weights are discarded before moving to quantizing the next layer.

During online inference, quantized metadata i.e. the bitmasks, grid indices and block scales is streamed directly into CPU registers or GPU SRAM, where low-bit representations are dynamically reconstructed on-the-fly into full FP16 or BF16 floating-point weights:

$$\hat{\mathbf{W}}_i =
d \cdot \Big( \text{sign}(\mathbf{b}_i) \odot \mathbf{c}_{\text{idx}} \Big) \quad \text{where } \mathbf{c}_{\text{idx}} \in \{\mathbb{D}_4, \mathbb{E}_8\}$$

In summary, I-Quants successfully resolves representation space bottlenecks of ultra-low bit regimes via swapping scalar quantization with vector quantization while minimizing memory overhead by streaming low-bits metadata during inference, which would otherwise incur high quantization error in K-Quants. However, I-Quants trades improvement in memory bandwidth and storage compression for an increase in computational overhead (arithmetic complexity) to perform bit shifts and masking operations for weights reconstruction on-the-fly, which is absent in K-Quants. Neither is a singular best choice as the approach selected depends on hardware constraints and target precision. K-Quant remains optimal at medium-to-high bits (4 to 8 bits) for when VRAM is sufficient, maximizing throughput of GPU kernel / CPU registers. In contrast, I-Quants excels at extremely low-bit regimes (2 to 3 bits) under restrictive memory bandwidth while attempting to preserve the representation capacity of model weights and accuracy. 