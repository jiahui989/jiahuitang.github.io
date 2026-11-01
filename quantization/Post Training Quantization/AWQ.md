# Backstory of Activation-Aware Quantization (AWQ)

The asymmetric distribution of real world data and internal covariant shift in deep neural network causes spikes and uneven distribution of activation channels. Subsequently, it leads to training instability i.e. explosive and vanishing gradient, and occurrence of representation collapse as activations propagate deeper into the network. Modern neural network architectures include normalization layers to standardize activations and avoid internal covariant shifts, but it can't prevent outliers. Failing to handle outliers gracefully leads to high quantization error when reducing the model precision level due to higher step size.

Per Channel quantization - a refined quantization technique compared to Per Tensor quantization aims to minimize the quantization step size for regular channels, isolated from channels with outliers. However, the same technique or vanilla base weight quantization - Round to Nearest (RTN) applied to weights that contributed to high activation (outliers / potentially salient information) would hurt the model accuracy, especially quantizing them aggressively to lower precision level (INT2, INT3, INT4).

Retaining salient weights and activation channels at its full precision while solely quantizing the remaining weights seems like a viable option. However, mixed precision of weights leads to memory fragmentation, blocking the speedup offered by GEMM BLAS Level 3 and increases computational overhead. Memory fragmentation occurs when channels are not stored in a contiguous vectorized fashion in VRAM, which is later translated into SRAM and registers in GPU. When computation in registers (initiated by warp threads) requests a contiguous section of data (made up of INT4 and FP16), it breaks the request (warp divergence) into multiple fragmented memory access (uncoalesced memory access) to grab the data serially. Thus, quantization process failed to leverage GEMM BLAS Level 3 and it wastes SRAM caching efficiency. Besides, having 2 different precision type require unifying the precision type before the arithmetic operation and converting from either direction introduces unnecessary computation overhead and runtime latency (upcasting e.g. INT4 to FP32) or lost in precision (downcasting e.g. FP32 to INT4).

# AWQ

AWQ recognizes that model weights associated with activation spikes upon interacting with features / activation tensor must be protected without the overhead of mixed precision. Thus, it gracefully protect salient weights through activation-aware scaling factor and weight auto-clipping, on top of Per Channel quantization.

## Activation-aware scaling factor

AWQ protect salient weights by introducing equivalence identity and shifts the quantization burden from weights to activations.

$$Y = WX = \left( W \cdot \operatorname{diag}(s) \right) \cdot \left( \operatorname{diag}(s)^{-1} X \right)$$

Upscaling salient $W$ resulted in constant rounding error and step size during quantization ($\Delta' \approx \Delta$). As activation tensor and scale factor are stored in FP16, there is no quantization error. Thus, downscaling the activation channels acts as a mathematical counterbalance to preserve layer's output while directly shrinking the net layer output error by a factor of $\frac{1}{s}$.

<div style="overflow-x: auto; margin-bottom: 20px;">

$$\Delta = \frac{\max(\vert{}\mathbf{w}\vert{})}{2^{N-1}}$$

$$\begin{aligned} \text{Step 1 (Offline Weight Quantization):} \quad & Q(W \cdot S) = \Delta' \cdot \text{Round}\left(\frac{W \cdot S}{\Delta'}\right) \implies \text{Weight Noise } \approx \Delta \cdot \text{RoundErr} \\ \text{Step 2 (Online Activation Scaling):} \quad & X_{\text{scaled}} = X \cdot S^{-1} \implies \text{Zero Quantization Noise (FP16/BF16)} \\ \text{Step 3 (FP16 GEMM in SRAM):} \quad & \text{Output Error} \approx \left(\Delta \cdot \text{RoundErr}\right) \cdot X \cdot S^{-1} = \mathbf{S^{-1} \cdot \text{Err}(Q(W)X)} \end{aligned}$$

</div>

Each scaling factor magnitude represents a ratioed average of all activations passing through channel $i$:
$$s_i = s_{X,i}^{\alpha}, \alpha \in [0, 1]$$

$$
S = \operatorname{diag}(s) = \begin{pmatrix}
s_1 & 0 & 0 & \dots & 0 \\
0 & s_2 & 0 & \dots & 0 \\
0 & 0 & s_3 & \dots & 0 \\
\vdots & \vdots & \vdots & \ddots & \vdots \\
0 & 0 & 0 & \dots & s_n
\end{pmatrix}
$$

$s_i$ is a ratioed average of activations per channel with a protected power scale factor to control the degree of scaling $\alpha$, i.e. the degree of protection on salient weights before quantization starts.
$\alpha$ = 0 equals to Round To Nearest (RTN) quantization as any value powered by 0 equals to 1.
$\alpha$ = 1 means complete protection against quantization, but risks over-compress non salient weights.

- 0 < $\alpha$ < 1 is a sweet spot to protect salient weight without destroying the precision of non salient weights.

The optimal hyperparameter $\alpha$ is found through grid searching between a set of predefined search space with the reconstruction error of output activation as its objective function.

$$\alpha^* = \arg\min_{\alpha} \left\| XW - (X \cdot \operatorname{diag}(s)) \cdot Q(W \cdot \operatorname{diag}(\frac{1}{s})) \right\|_F^2$$

## Weight Auto-Clipping

While scaling aims in minimizing quantization error, it only reduces the inter-channel variance. Intra-channel outlier persisted relative to the change in representation ranges. It means the problem with large step size persists upon quantization, so does the quantization error.

To address large quantization step sizes, auto clipping targets the outliers by capping weights based on the **dynamic clipping threshold** $c$ proportional to the maximum absolute value of the specific scaled weights distribution. The clipping ratio $c$ is determined via grid searching a predefined search space and the optimal $c$ should minimize the reconstruction error of outputs of the quantized layer and its full precision counterpart.

<div style="overflow-x: auto; margin-bottom: 20px;">

$$W_{\text{clipped}} = \text{clamp}\left(W', \; -c^* \cdot \max|W'|, \; c^* \cdot \max|W'|\right), W'=\text{diag}(s_X^\alpha)⋅W$$

</div>

The optimal $\alpha$ and $c$ are grid searched simultaneously and represented by the following formula:

<div style="overflow-x: auto; margin-bottom: 20px;">

$$(\alpha^, c^) = \arg\min_{\alpha, c} \left\| XW - \left(X \cdot \text{diag}(s_X^\alpha)^{-1}\right) \cdot Q\left(\text{clamp}\left(\text{diag}(s_X^\alpha) \cdot W, \; -c \cdot \max| \text{diag}(s_X^\alpha) \cdot W |, \; c \cdot \max| \text{diag}(s_X^\alpha) \cdot W |\right)\right) \right\|_F^2$$

</div>

## Mathematical goals vs Hardware realities

While activation aware scaling and auto-clipping mathematically minimizes quantization error to preserve model accuracy, hardware-inefficient mix-precision quantization used in protecting the salient weights are addressed via bit packing with vectorized access via shift/masking reconstruction and fused kernel.

### Bit Packing with Vectorized Access

Bit packing with vectorized access is a technique used in processing multiple bits simultaneously instead of sequentially processing individual bits. It is relevant to AWQ as AWQ quantizes model weights as INT4 instead of FP16/FP32 but they're packed and stored as a single UINT32 (8 blocks of INT4) to increase information throughput / data density.

It choose to quantize and store model weights at a lower precision as it already has activation-aware scaling to protect salient weights and this reduces model storage requirements and memory traffic. The INT4 quantized model weights are loaded into VRAM and ready to be loaded into SRAM. Once the packed INT4s are received in the register, they are unpacked via bit manipulation via bitwise right shift (>>) and bitwise AND (&) operation.

$$\text{packed\ val} = [\underbrace{w_7}{\text{bits 28-31}} \mid \dots \mid \underbrace{w_2}{\text{bits 8-11}} \mid \underbrace{w_1}{\text{bits 4-7}} \mid \underbrace{w_0}_{\text{bits 0-3}}]$$


<div style="overflow-x: auto; margin-bottom: 20px;">

$$w_i = \underbrace{
  \left(
    \underbrace{\text{packed\_val}}_{\text{32-bit UINT32 register holding 8x INT4 weights}}
    \gg
    \underbrace{4 \cdot i}_{\text{Bit offset to target } i\text{-th weight}}
  \right)
}_{\text{Moves desired 4-bit weight } w_i \text{ down to bits 0--3}}
\&
\underbrace{\text{0x0F}}_{\text{4-bit mask (binary } 00001111_2 \text{ / decimal } 15)}
$$

</div>

Upon unpacking, they're dequantized to FP16/FP32 for GEMM operation with FP16/FP32 activation tensor, resulting in activation matrix for the layer. The dequantized weights are discarded upon GEMM activation calculation. This is how AWQ gained its reputation to be a W4A16 quantization.
<small>**Note**: Data density is determined by the payload (the variables you care about), not the container (the bus or register width). Combining multiple blocks of INT4 packed as a single UINT32 has the data density of INT4 because they're distinct pieces of data fitted inside a 32 bit wide box. A single UINT32 will not inherit this benefit as itself is a single piece of information.</small>

### Fused Kernel in Inference Engine

Fused kernel is used in AWQ to eliminate the performance bottleneck of launching separate kernels for intermediate scaling calculation. Referencing the equivalence identity introduced in the [formula](#activation-aware-scaling-factor), $X \cdot \operatorname{diag}(s)$ must be calculated online as X changes according to the input received whereas $\operatorname{diag}(s)^{-1}$ and $W$ are static matrix calculated and saved offline during calibration for online inferencing.
It skips launching a separate kernel for the dot product computation of scaling with input tensor by attaching multiplication of $\operatorname{diag}(s)$ to the preceding normalization layer (e.g. LayerNorm, RMSNorm).

<small>Short hack: Layer normalization (LayerNorm) normalizes every single token of in every sequence with the mean and variance calculated purely from the token's own embedding whereas RootMeanSquare Normalization (RMSNorm) normalizes the same as LayerNorm except it discard mean subtraction, performing proportional magnitude scaling only to shrink all dimensions proportionally. Discarding mean centering prevent shifting the origin of the coordinate system and the directional ray of feature vector, retaining the relative activation ratio and dominant spikes relative to the origin.</small>
