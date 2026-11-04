# Backstory of SmoothQuant
Quantization is a promising way in reducing the cost of LLM through lowering the weights and activations' precision level, which directly reduces GPU memory size and bandwidth requirements and accelerates compute-intensive operations. Quantizing weights are easy as their values normally follow a uniform distribution thus are relatively stable and predictable. However, quantizing activations is challenging as they suffer from systematic large-magnitude outliers which makes a channel to have values significantly higher than the rest, increasing quantization error and degrade accuracy.

Moreover, outliers persist in fixed channels, i.e. the variance among channels for a given token will be large (activations from the outlier channels are large but others are relatively small) but the variance between the magnitudes within a given channel remains small. Therefore, if per-channel quantization is performed on activations, it quantization error would be smaller. However, per-channel quantization doesn't match well to hardware-accelerated GEMM kernels, forcing them into the kernel interrupts the fast GEMM of activation tensor and weights, only to perform the scaling math to activations and weights at the inner dimension. To retain the computation efficiency of GEMM, the viable option is to apply scaling at the outer dimension (per-token activation quantization - a slightly better option than per-tensor quantization but doesn't address the difficulty of activation quantization):

$$\mathbf{Y} = \text{diag}(\Delta_{\mathbf{X}}^{\text{FP16}}) \cdot (\bar{\mathbf{X}}^{\text{INT8}} \cdot \bar{\mathbf{W}}^{\text{INT8}}) \cdot \text{diag}(\Delta_{\mathbf{W}}^{\text{FP16}})$$


# SmoothQuant
SmoothQuant realizes these quantization difficulties and proposed to migrate the quantization difficulty from activations to weights, both shares the burden of quantization. The migration is done by smoothing the input activation through dividing it by a per channel smoothing factor:
$$s_j = \frac{\max(|X_j|)^{\alpha}}{\max(|W_j|)^{1-\alpha}}$$

Thus, the activations and weights are scaled as follows:
$$\mathbf{Y} = (\mathbf{X} \, \operatorname{diag}(s)^{-1}) \cdot (\operatorname{diag}(s) \, \mathbf{W}) = \hat{\mathbf{X}} \hat{\mathbf{W}}$$

SmoothQuant applies scale smoothing on input activations of self-attention and feed-forward layers and quantizes compute-heavy operations i.e. all linear layers, BMM in attention layers to W8A8 (INT8). It keeps lightweight operations e.g. LayerNorm, Softmax in FP16. With this, the inference latency and memory usage are reduced compared
with the mixed-precision activation quantization baseline.