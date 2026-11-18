# Backstory and Motivation of Hybrid Quantization (HyQuant)


Chain-of-Thoughts reasoning in LLMs has shifted the answer paradigm from brief answers to have long multi-step reasoning monologues before outputting the final response. Depending on the task complexity (i.e. straightforward basic definition tasks vs. advanced logic multi-step mathematical proofs), the corresponding context length of COT and computational time per query scales accordingly.


When a query passes through an LLM, in both Prefill and Decode stages, attention scores are calculated between tokens (current token with its preceding of the input sequence or preceding tokens from input sequence with the appended next token predicted). As every token correlates with each other differently (some naturally higher or lower, or possibly acting solely as an attention sink), this answers the unevenly distributed attention score matrix.


<details style="border: 1px solid #e1e4e8; border-radius: 6px; padding: 12px 16px; background-color: #fafbfc; margin: 20px 0;">
  <summary style="font-weight: 600; cursor: pointer; color: #7e7e7e; outline: none; user-select: none;">More on how LLM works</summary>
  <div style="margin-top: 12px; padding-top: 12px; border-top: 1px solid #e1e4e8; color: #24292e;">
  
On a high-level, a typical autoregressive LLM translates text into tokens via tokenization - a set of predefined vocabulary understood by the LLM. Each token is converted into a dense numerical vector called embedding that encodes the token's semantics within a vector space.

Each token embeddings are multiplied by 3 randomly initialized weight matrix: $W_Q$, $W_K$, $W_V$ to form its distinct representation of the Query ($Q$), Key ($K$), and Value ($V$) vectors. The $Q$, $K$, $V$ are the central components of the attention mechanism occuring at the attention head. $Q$ of a token interacts with every other token's  (or preceding tokens for causal masking) $K$ to compute attention weights, quantifying how strongly a token relates to the preceding tokens in context. These weights are then used to dynamically weight and adjust the degree of influence of each token on the current token being focused on via multiplying them with the corresponding other tokens' $V$. The attention score for the focused token are as follows:

<div style="overflow-x: auto; margin-bottom: 20px;" align="center">

$$\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^{T}}{\sqrt{d_{k}}}\right)V$$

$$
\small
\begin{aligned}
Q &:\quad\text{A vector representing the type of information the token searches for in other attendable tokens.} \\\\
K^T &:\quad\text{A transposed vector representing the type of information the token carries.} \\\\
V &:\quad\text{A vector representing the actual information carried by the token or providable to other tokens.} \\\\
d_{k} &:\quad\text{The dimension of the attention head.}
\end{aligned}
$$
</div>

When Multi-Head Attention is used, the outputs from all individual attention heads are concatenated and multiplied by the linear projection matrix $W_O$. It proceeds with residual connection and layer normalization before FFN for next token prediction.

  </div>
</details>


When quantization disregards the high correlations between tokens, attention sinks and semantically relevant tokens that are continuously referenced by subsequent tokens, homogeneously and uniformly quantizing them on token-basis causes excessive compression of high-score positions, weakening the correlation expressions and introduces quality degradation from large quantization error, in which is minimizable by utilizing the quantization budget of less-significant correlated tokens. 


# HyQuant
Motivated by the aforementioned idea, HyQuant uses mixed precision quantization to keep tiny but important set of vertical-line positions and the recent sliding window's Key $K$ and Value $V$ vectors in full precision while suppresses the rest to lower bit-width. To begin, the $K$ vector positions of every layer or attention head are segmented into 3 disjoint subsets:

$$ K = K_{VL} \cup K_{Win} \cup K_{Q} $$

$$
\small
\begin{aligned}
K_{VL}  &:\quad \text{Vertical-line positions from non-current sliding window.} \\
K_{Win} &:\quad \text{A fixed sliding window at the end of prefill query.} \\
K_{Q}   &:\quad \text{The remaining majority of } K \text{ to be quantized.}
\end{aligned}
$$


$K_{Win}$ of the current query index $t$ is defined as:

$$ K_{Win} = \{k \mid k \in [\max(0, t - W), t - 1]\} $$

$$
\small
\begin{aligned}
t &:\quad \text{Current query index.} \\
W &:\quad \text{A pre-defined window size.} \\
\end{aligned}
$$

As the active sliding window is defined, its non-window prefix counterpart relative to the same query index $t$ is defined as:
$$
\begin{aligned}
K_{\text{pre}}(t) = K \setminus K_{\text{Win}}(t)
\end{aligned}
$$

$$
\small
\begin{aligned}
K_{\text{pre}}(t) &:\quad \text{The non-prefix window relative to } t.
\end{aligned}
$$

Only top $\rho$ vertical-lines attention scores to preserve in full precision at query token position $t$ are estimated with respect to the tail-query proxy, i.e. according to the averaged $W$ query processed, which vertical-lines remained significant, which is an indication of its persistence attendance and importance throughout the entire token sequence. 

<details style="border: 1px solid #e1e4e8; border-radius: 6px; padding: 12px 16px; background-color: #fafbfc; margin: 20px 0;">
    <summary style="font-weight: 600; cursor: pointer; color: #7e7e7e; outline: none; user-select: none;">More on Vertical-line identification</summary>
    <div style="margin-top: 12px; padding-top: 12px; border-top: 1px solid #e1e4e8; color: #24292e;">
Given,

$$Q \in \mathbb{R}^{B \times H_Q \times L_Q \times D}, \quad K \in \mathbb{R}^{B \times H \times L_K \times D}, \quad H \in \{H_Q, H_{KV}\}, \quad g = \frac{H_Q}{H_{KV}}$$

$$
\small
\begin{aligned}
B &:\quad \text{The batch size of input sequence.} \\
H_Q &:\quad \text{Total number of Query attention head.} \\
H_{KV} &:\quad \text{Total number of Key Value attention head.} \\
L_Q &:\quad \text{Total sequence length of the Query vector.} \\
L_K, L_V&:\quad \text{Total sequence length of the Key and Value vector.} \\
D &:\quad \text{The hidden dimension of the layer.} \\
g &:\quad \text{The Group-Query Attention (GQA) group size.} \\
\end{aligned}
$$

When the $L_K$ is longer than $W$, i.e. $K_{pre}$ exists:
$$P = \max(0, L_K - W)$$

The process of finding the vertical-line candidates resumed with getting the tail-query proxy $\bar{Q}$ and the Key's non-prefix window $K^{pre}$ during vertical-line attention estimation:


$$t = \min(W, L_Q)$$
$$\bar{Q} = \frac{1}{t} \sum_{i=L_Q - t + 1}^{L_Q} Q_{:,:,i,:}, \quad K^{\text{pre}} = K_{:,:,1:P,:}$$

Once $\bar{Q}$ and $K^{\text{pre}}$ are calculated, attention scores are calculated starting with verifying whether the attention heads $H$ in Key tensor $K$ equals to $H_Q$ or otherwise. When they are equal ($H = H_{Q}$), $H$ and $H_Q$ shares the same attention head ratio and thus have matching dimension to straightforwardly perform attention scoring: 

$$S = \bar{Q} (K^{\text{pre}})^{\top} \in \mathbb{R}^{B \times H_Q \times P}$$

$$
\small
\begin{aligned}
S &:\quad \text{The attention score tensor.}
\end{aligned}
$$

When they are not equal ($H \neq H_{Q}$), attention mechanism i.e. GQA is used where $H : H_Q < 1 : 1$, $\bar{Q}$ is reshaped via zero-copy view transformation into a dimension of $H_{KV}$ groups of size $g$, denoted as $\bar{Q}^g$. The reshaping allows the proxy query tensor to have the same dimension as the native KV head $H_KV$, enabling fast GEMM on attention score tensor $S$ calculation instead of opting to replicating the KV head copies across all $H_Q$ that introduces intermediate tensor materialization overhead. The resulting $S$ is reshaped back to match the dimension of $H_Q$:

$$\bar{Q} \in \mathbb{R}^{B \times H_Q \times D} \quad \longrightarrow \quad \bar{Q}^g \in \mathbb{R}^{B \times H_{KV} \times g \times D}$$

$$S_{b,h,r,p} = \sum_{d=1}^{D} \bar{Q}^g_{b,h,r,d} \, K^{\text{pre}}_{b,h,p,d} \quad \xrightarrow{\text{Reshape}} \quad S \in \mathbb{R}^{B \times H_Q \times P}$$

$$
\small
\begin{aligned}
b &\in \{1, \dots, B\} :\quad \text{Batch index.} \\
h &\in \{1, \dots, H_{KV}\} :\quad \text{Key/Value head (group) index.} \\
r &\in \{1, \dots, g\} :\quad \text{Query head index within a GQA group, where } g = H_Q / H_{KV}. \\
p &\in \{1, \dots, P\} :\quad \text{Non-window prefix token index, where } P = \max(0, L_K - W). \\
d &\in \{1, \dots, D\} :\quad \text{Head feature dimension (contracted/summed over).}
\end{aligned}
$$

With $S$, a TopK operation is applied to select the $k$ highest-scoring column indices from $S$.

$$k = \min\left(P, \, \max\left(1, \, \lceil P \cdot r \rceil\right)\right)$$

$$
\small
\begin{aligned}
k &:\quad \text{Final integer number of vertical-line tokens retained in full precision } (1 \le k \le P). \\
P &:\quad \text{Length of the non-window prefix, where } P = \max(0, L_K - W). \\
r &:\quad \text{Target retention ratio of Vertical-lines } r \in (0, 1]. \\
\end{aligned}
$$
<br>

$$\mathcal{I} = \text{TopK}(S, \, k, \, \text{dim}=-1, \, \text{largest}=\text{True}) \in \mathbb{Z}^{B \times H_Q \times k}$$


$$
\small
\begin{aligned}
\mathcal{I} &:\quad \text{Output tensor of selected vertical-line key indices } \mathcal{I} \in \mathbb{Z}^{B \times H_Q \times k} \text{ within } [0, P).\\
S &:\quad \text{Column-wise attention score tensor } S \in \mathbb{R}^{B \times H_Q \times P}. \\
\text{dim}=-1 &:\quad \text{Axis specifier for \texttt{TopK} to operate along dimension } P. \\
\text{largest} &:\quad \text{Boolean flag to return } k \text{ highest-scoring elements from }\texttt{TopK} \\
\end{aligned}
$$
</div>
</details>

Naive handling of mixed precision during quantization introduces computation overhead stemmed from unifying mixed precisions into a single precision representative as fast GEMM cannot be performed on a matrix of mixed precision. Regardless of upscaling or downscaling to specific precision levels, it unnecessarily increases memory bandwidth overhead for storing higher precision values and increases quantization error from suppressing quantization bits respectively. 

To counteract, HyQuant separates the quantization and dequantization of attention layers according to precision levels. Additionally, its attention score computation leverages a running online softmax to execute the fast GEMMs in GPU SRAM and has on-the-fly quantization and dequantization without kernel launching overhead and HBM roundtrips for data fetching through kernel fusion within the attention scoring computation. Both further pushes the limits of speed gains on the overall quantization and dequantization operation.

Attention score computation is possible within the GPU's fast SRAM using GEMMs is because for a single query block $Q$, $K$ and $V$ are conceptually split by their precision levels prior to any operation, i.e. dequantization and attention score calculation as manifested: 

$$\mathcal{K}_{\text{FP}} = \mathcal{K}_{\text{VL}} \cup \mathcal{K}_{\text{Win}}$$

$$
\small
\begin{aligned}
K_{\mathrm{FP}} &:\quad \text{The full-precision key tensors}. \\
\mathcal{K}_{\mathrm{VL}} &:\quad \text{The vertical-line key positions.} \\
\mathcal{K}_{\mathrm{Win}} &:\quad \text{The local sliding-window key positions.} \\
\end{aligned}
$$

<br>

$$(\mathcal{K}, \mathcal{V}) = (\mathcal{K}_Q, \mathcal{V}_Q) \cup (\mathcal{K}_{\text{FP}}, \mathcal{V}_{\text{FP}})$$

$$
\small
\begin{aligned}
(\mathcal{K}, \mathcal{V}) &:\quad \text{The complete partitioned key and value sets.} 
\end{aligned}
$$

<br>

$$\hat{K}_{Q} = \mathrm{DeQuant}(K_{Q}), \quad \hat{V}_{Q} = \mathrm{DeQuant}(V_{Q})$$

$$
O = \text{Softmax}\left( \frac{Q\hat{K}_Q^\top}{\sqrt{d}} \;\middle\|\; \frac{QK_{\text{FP}}^\top}{\sqrt{d}} \right) \cdot \left( \hat{V}_Q \;\middle\|\; V_{\text{FP}} \right)
$$

$$
\small
\begin{aligned}
O &:\quad \text{The fused hybrid-precision attention output tensor.}\\
\hat{K}_{Q}, \hat{V}_{Q} &:\quad \text{The low-bit key and value tensors dequantized on the fly within the fused kernel for attention calculation.} \\
d &:\quad \text{The head dimension.} \\
\parallel &:\quad \text{Concatenation along the key sequence dimension.}
\end{aligned}
$$

<details style="border: 1px solid #e1e4e8; border-radius: 6px; padding: 12px 16px; background-color: #fafbfc; margin: 20px 0;">
    <summary style="font-weight: 600; cursor: pointer; color: #7e7e7e; outline: none; user-select: none;">More info on Prefill, KV Cache Organization and Decode:</summary>
    <div style="margin-top: 12px; padding-top: 12px; border-top: 1px solid #e1e4e8; color: #24292e;">
<b>HyQuant Prefill:</b>

HyQuant Prefill starts with identifying the vertical-line keys indexes to keep in full precision and reordering them to appear right before the full-precision current sliding window keys.

<div style="overflow-x: auto; margin-bottom: 20px;" align="center">

$$
\begin{aligned}
\mathcal{I}_{\mathrm{Win}} &= [L_{K} - W,\; L_{K}), \quad \mathcal{I}_{\mathrm{VL}} = \mathrm{Sort}\!\left(\mathrm{VTI}(Q, K, W, \rho)\right) \subseteq [0,\; L_{K} - W), \quad \mathcal{I}_{Q} = \mathrm{Sort}\!\left([0,\; L_{K} - W) \setminus \mathcal{I}_{\mathrm{VL}}\right)\\
\end{aligned}
$$

$$
\begin{aligned}
K_{\mathrm{Win}} = K_{:,:, \mathcal{I}_{\mathrm{Win}}, :}, \quad K_{\mathrm{VL}} &= K_{:,:, \mathcal{I}_{\mathrm{VL}}, :}, \quad K_{Q} = K_{:,:, \mathcal{I}_{Q}, :}

\end{aligned}
$$

$$
\small
\begin{aligned}
L_{K} &:\quad \text{The Key sequence length.} \\
W &:\quad \text{The pre-fixed local sliding-window size.} \\
\rho &:\quad \text{The ratio of top vertical-line tokens retained from the non-window prefix.} \\
\mathcal{I}_{\mathrm{Win}},\, K_{\mathrm{Win}} &:\quad \text{The local sliding-window index range and its corresponding full-precision key slice.} \\
\mathcal{I}_{\mathrm{VL}},\, K_{\mathrm{VL}} &:\quad \text{The chronologically sorted top-}\rho \text{ vertical-line indices and gathered full-precision key buffer.} \\
\mathcal{I}_{Q},\, K_{Q} &:\quad \text{The chronologically sorted remaining key indices to be quantized.} \\
\mathrm{Sort}(\cdot) &:\quad \text{Ascending sort by original token position for preserving causal order.}
\end{aligned}
$$

</div>

Attention scoring are executed separately across $K_{Win}$, $K_{VL}$ and $K_{Q}$. For $K_{Q}$, additional steps are taken to calculate the quantization scales for itself and for the $Q$ block. At the end of the Prefill stage, an output block $O_{b}$, i.e. the attention score for a block of $Q$ denoted as $Q_b$:

<div style="overflow-x: auto; margin-bottom: 20px;" align="center">

$$
\begin{aligned}
acc_{Q} &= \exp\!\left((Q_{b}^{Q} K_{Q}^{Q^{\top}})(s^{Q} s^{K})\alpha - m\right) V_{Q}, &\qquad \ell_{Q} &= \sum \exp\!\left((Q_{b}^{Q} K_{Q}^{Q^{\top}})(s^{Q} s^{K})\alpha - m\right) \\[6pt]
acc_{\mathrm{VL}} &= \exp\!\left(Q_{b} K_{\mathrm{VL}}^{\top}\alpha - m\right) V_{\mathrm{VL}}, &\qquad \ell_{\mathrm{VL}} &= \sum \exp\!\left(Q_{b} K_{\mathrm{VL}}^{\top}\alpha - m\right) \\[6pt]
acc_{\mathrm{Win}} &= \exp\!\left(\mathcal{M}(Q_{b} K_{\mathrm{Win}}^{\top})\alpha - m\right) V_{\mathrm{Win}}, &\qquad \ell_{\mathrm{Win}} &= \sum \exp\!\left(\mathcal{M}(Q_{b} K_{\mathrm{Win}}^{\top})\alpha - m\right) \\[8pt]
O_{b} &= \frac{acc_{Q} + acc_{\mathrm{VL}} + acc_{\mathrm{Win}}}{\ell_{Q} + \ell_{\mathrm{VL}} + \ell_{\mathrm{Win}}}
\end{aligned}
$$

$$
\small
\begin{aligned}
O_{b} &:\quad \text{The final normalized hybrid-precision attention output block (} acc/\ell \text{).} \\
acc_{Q},\, \ell_{Q} &:\quad \text{Online softmax numerator and denominator contributions from the quantized prefix } \mathcal{K}_{Q}. \\
acc_{\mathrm{VL}},\, \ell_{\mathrm{VL}} &:\quad \text{Online softmax numerator and denominator contributions from the full-precision vertical-line segment } \mathcal{K}_{\mathrm{VL}}. \\
acc_{\mathrm{Win}},\, \ell_{\mathrm{Win}} &:\quad \text{Online softmax numerator and denominator contributions from the full-precision sliding window } \mathcal{K}_{\mathrm{Win}}. \\
m &:\quad \text{The shared running row-wise maximum score updated across all three online softmax segments via } \mathrm{FlashOS}. \\
Q_{b},\, Q_{b}^{Q} &:\quad \text{The full-precision and quantized query blocks, with block scale } s^{Q} = \max(|Q_{b}|)/c_{B},\; B \in \{\mathrm{INT8},\, \mathrm{FP8}\}. \\
K_{Q}^{Q},\, s^{K} &:\quad \text{The quantized prefix key tiles and per-tile scale } s_{T}^{K} = \max(|K_{T}|)/c_{B},\; B \in \{\mathrm{INT8},\, \mathrm{FP8}\} \\
K_{\mathrm{VL}},\, V_{\mathrm{VL}} &:\quad \text{The full-precision vertical-line key and value tiles.} \\
K_{\mathrm{Win}},\, V_{\mathrm{Win}} &:\quad \text{The full-precision local sliding-window key and value tiles.} \\
V_{Q} &:\quad \text{The prefix value tiles corresponding to } \mathcal{K}_{Q}. \\
\mathcal{M}(\cdot) &:\quad \text{The per-row causal mask applied within the local window } \mathcal{K}_{\mathrm{Win}} \text{ by preserving ascending chronological order alongside the sorted } \mathcal{I}_{Q},\, \mathcal{I}_{\mathrm{VL}}\text{.} \\
\alpha &:\quad \text{The attention scaling factor } 1/\sqrt{d}.
\end{aligned}
$$

</div>

<b>HyQuant KV Cache Organization for Prefill to Decode transition:</b>
During Prefill, the $K$ and $V$ tensors received are yet optimized into a mixed precision KV cache structure. Thus, KV cache organization (FREEZE) occurs right before the decode stage for this purpose, delegating quantization decision (groupwise) to it to avoid burdening every decode step with quantizing $K$ and $V$ tensors and re-scoring the attention of prefill tokens. At the end of FREEZE stage, the KV buffers i.e. $K_Q$, $V_Q$, $K_{VL}$, $V_{VL}$, $K_{Win}$, $V_{Win}$, $K_S$, $V_S$ are obtained.

<div style="overflow-x: auto; margin-bottom: 20px;" align="center">
$$(K^{\mathrm{Win}}, V^{\mathrm{Win}}) = \big(K_{:,:, -W:, :},\; V_{:,:, -W:, :}\big)$$
$$\mathcal{I}_{\mathrm{VL}} = \mathrm{VTI}(Q_{\mathrm{tail}}, K, W, \rho), \quad (K^{\mathrm{VL}}, V^{\mathrm{VL}}) = \big(K_{:,:, \mathcal{I}_{\mathrm{VL}}, :},\; V_{:,:, \mathcal{I}_{\mathrm{VL}}, :}\big)$$

$$
\mathcal{I}_{Q} = [0, N - W) \setminus \mathcal{I}_{\mathrm{VL}}, \quad (K^{Q}, V^{Q}) = \Big(\mathrm{Quant}_{B_{K}}(K_{:,:, \mathcal{I}_{Q}, :}; G),\; \mathrm{Quant}_{B_{V}}(V_{:,:, \mathcal{I}_{Q}, :}; G)\Big)
$$

$$\\[6pt]
(K^{S}, V^{S}) = \emptyset_{W_{s}} (\text{initialized empty staging buffer}), \quad \mathrm{Free}(K, V)$$

$$
\small
\begin{aligned}
K,\, V &:\quad \text{The full-precision prefill key and value tensors of length } N \text{ (discarded after reorganization).} \\
K^{\mathrm{Win}},\, V^{\mathrm{Win}} &:\quad \text{The full-precision local sliding-window KV buffer covering the last } W \text{ tokens.} \\
\mathcal{I}_{\mathrm{VL}} &:\quad \text{The fixed vertical-line token indices identified once via } \mathrm{VTI} \text{ using tail queries } Q_{\mathrm{tail}} \text{ and ratio } \rho. \\
K^{\mathrm{VL}},\, V^{\mathrm{VL}} &:\quad \text{The full-precision vertical-line KV buffer extracted at indices } \mathcal{I}_{\mathrm{VL}}. \\
\mathcal{I}_{Q} &:\quad \text{The remaining non-window prefix indices } [0, L_K - W) \setminus \mathcal{I}_{\mathrm{VL}} \text{ assigned to low-bit quantization.} \\
K^{Q},\, V^{Q} &:\quad \text{The packed low-bit quantized prefix KV buffers quantized at bitwidths } (B_{K}, B_{V}) \text{ under group size } G. \\
K^{S},\, V^{S} &:\quad \text{The empty full-precision staging KV buffer of capacity } W_{s} \text{ for newly generated decode tokens before being merged into the hybrid layout to avoid recomputing global token attention at every decode step.}
\end{aligned}
$$

</div>

<b>HyQuant Decode:</b>
With KV buffers from FREEZE and a single token query $q_t$, decode starts with splitting $K^Q$ into $S$ chunks along the sequence axis for parallel attention scoring. In every $s$-th chunk ($s \in \{1, \dots, S\}$), its corresponding $\hat{K_s}$ and $\hat{V_s}$ are dequantized on the fly from packed low-bit storage and $q_{t} \in \mathbb{R}^{B \times H_{Q} \times d}$ is reshaped by grouping them to g of its KV heads $q_{t}^{g} \in \mathbb{R}^{B \times H_{KV} \times g \times d}$. $q_{t}^{g}$ is then sliced per batch item and KV head into 2D query tile: $\tilde{q}_{t} \in \mathbb{R}^{g \times d}$ to use GEMMs in calculating the online softmax numerator $acc_s$ and denominator $l_s$, and running row-wise maximum attention score seen so far in the $s$. 

At the end of the parallel execution of prefix attention scoring, the global $m$ is calculated by taking the max across all $s$ chunks and scaling it on every $acc_s$ and $l_s$ by $\exp(m_s - m)$ for numerical stability. The $acc_s$ and $l_s$ is reduced/summed across $S$ dimension, leaving a single $l$ scalar ($\ell \in \mathbb{R}^{g \times 1}$) and $acc$ vector ($acc \in \mathbb{R}^{g \times d}$).

The attention scoring for the full precision vertical-lines tokens ($K^{VL}$,$V^{VL}$), staging buffer ($K^{S}$,$V^{S}$) and sliding window ($K^{Win}$,$V^{Win}$) are executed sequentially the same as in Prefill stage, excluding the per-row causal mask for $K^{Win}$ as only a single token $q_t$ is processed to finally resulted in $O_t$.

</div>
</details>

A few takeaways / ablation studies on HyQuant:
<ol>

1. Protecting top-$k$ prefix vertical-lines and sliding window in full precision while quantizing the rest to low-bits reduces the layer MSE during the Prefill stage and its accuracy on benchmarks that demands long context evaluation are on-par with its full-precision counterpart.

2. Fusion kernel - attaching dequantization in attention and KV cache compression by adapting mixed precision effectively reduces memory bandwidth requirements and peak memory occupation.

3. Increasing the retention ratio $k$ of vertical-lines improves accuracy but at the cost of higher KV budget. 5% is suggested as the practical trade-off between memory-bandwidth and performance.

4. Increasing the pre-defined window size $W$ improves accuracy possibly stemming from more recent tokens being retained in full-precision.
</ol>
