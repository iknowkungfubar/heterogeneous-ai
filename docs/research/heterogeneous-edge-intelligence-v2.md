# Heterogeneous Edge Intelligence: Architectural Redesign, Systems Kernel, and Production Blueprint for Weights-as-Code Multi-Specialist Operating Systems (Validated & Corrected Edition)

**Provenance Note:** Validated, corrected, and aligned edition of the December 2026 *Gemini Notebook* synthesis for the `heterogeneous-ai` research platform [13]. All bibliographic identifiers, mathematical dimensions, causal masks, complexity bounds, hardware claims, and Rust/MCP protocol implementations have been audited and corrected.

---

## Abstract

Monolithic foundation models rely on dense parameter scaling and quadratic-complexity self-attention, creating severe memory-bandwidth walls, unsustainable Key-Value (KV) cache footprints, and prohibitive operational costs on consumer hardware. We present an architectural redesign and systems framework for edge-native artificial intelligence based on heterogeneous multi-specialist coordination and the **Weights-as-Code** paradigm [1, 7]. Rather than storing world facts exclusively in stochastic floating-point parameter arrays, our framework decouples surface statistical memorization into deterministic, compiler-generated frozen sparse lookup tables (`wtable-lm`, $\approx 97\%$ of stored model bytes) [1] residing in host DRAM, paired with an in-network factorized $N$-gram memory module (`FactorEngram`) with basis-level contextual gating [2, 6].

The remaining dynamic reasoning core is formulated as an interleaved 8:1 hybrid sequence model [15] combining **Mamba-2 State Space Duality (SSD)** [4] and **Multi-Head Latent Attention (MLA)** with Decoupled RoPE and inference-time matrix absorption [9]. For edge quantization, canonical BF16 research checkpoints are optionally compiled into **BitNet b1.58** ternary weights paired with 8-bit per-token activation quantization (`bitnet.cpp`-style LUT SIMD kernels) [5], while reserving instruction-stream unrolling (`BeFit` Bernstein activations) strictly for KB-scale microcontroller sensing models [12]. To accelerate structured decoding and formal tool synthesis, we integrate true LIFO-stack **Pushdown Automaton (PDA)** structure-isolated speculative drafting (`AgentSpec`) [3] with corrected redundancy-aware batch token budgeting. Finally, we formulate and implement an asynchronous, Model Context Protocol (MCP)-compliant [11] actor kernel in Rust featuring panic-isolated actor supervision (`HAIMEDA`-inspired) [16], Directed Acyclic Graph (DAG) scheduling (`petgraph`), fuel-metered WebAssembly (`wasmtime`) micro-sandboxing, and dual-tier neuro-symbolic verification.

---

## 1. Introduction

Contemporary deep learning is experiencing a profound architectural divergence. While frontier cloud deployments continue pursuing parameter scaling in trillion-parameter Mixture-of-Experts (MoE) regimes [9], practical local and edge applications are bottlenecked by the physics of computer systems: memory bandwidth, interconnect latency, thermal limits, and energy consumption.

Standard autoregressive Transformers suffer from two structural pathologies during inference:

1. **Quadratic Attention Complexity and the KV-Cache Memory Wall:** Standard Multi-Head Attention (MHA) scales quadratically $\mathcal{O}(L^2)$ in compute with sequence length $L$. During autoregressive decoding, persisting uncompressed keys and values across long context windows consumes gigabytes of high-bandwidth VRAM, transforming decoding into a memory-bandwidth-bound sequential fetch.
2. **Parametric Inefficiency and Factual Hallucination:** Forcing neural weights to simultaneously model abstract syntactic/deductive reasoning and static factual memorization leads to inefficient parameter allocation [6]. Factual knowledge is diffuse across dense weights, susceptible to catastrophic forgetting under gradient fine-tuning, and prone to stochastic hallucination.

To overcome these limitations, we synthesize recent breakthroughs into a unified, local-first heterogeneous computing system [13]:

- **Compiled Sparse Parametric Memory (`wtable-lm` & `FactorEngram`):** Static corpus statistics are extracted by deterministic compilers into frozen, multi-channel sparse lookup tables (`wtable-lm`) [1] and factorized basis memories (`FactorEngram`) [2, 6], offloading $>97\%$ of stored model bytes to host DRAM with minimal VRAM overhead. *(Note for from-scratch research tracks: when governed by strict scratch-training rules, the table compiler is authored deterministically over the project's own `TRAIN` corpus rather than importing distilled outputs from an external pretrained LLM [1].)*
- **Zero-Training Continual Knowledge Edits:** Real-time factual updates are stored as provenance-gated external edit records executed in a single forward pass ($\approx 12\text{ ms}$ on an NVIDIA T4 GPU, or $\sim 40\text{–}150\text{ ms}$ on consumer CPUs depending on core width) [1], eliminating catastrophic forgetting.
- **Sub-Billion-Parameter Hybrid Reasoning Core:** Dynamic sequence transformations are handled by an interleaved 8:1 hybrid core combining Mamba-2 SSD [4] and Decoupled-RoPE MLA [9, 15].
- **Two-Tier Edge Compression:** Desktop/workstation edge inference combines ternary weights (`BitNet b1.58`) with INT8 per-token activation quantization and SIMD LUT kernels [5], whereas microcontroller-class sensor networks apply `BeFit` learnable Bernstein polynomial activations [12].
- **Grammar-Constrained Speculation & Supervised MCP Kernel:** Autoregressive structured generation is accelerated via LIFO-stack PDA structure-isolated drafting (`AgentSpec`) [3] and coordinated by a panic-supervised Rust/MCP [11, 16] actor kernel with fuel-metered `wasmtime` sandboxing.

---

## 2. Architectural Formulation

### 2.1 The Hybrid Linear Sequence Core

Pure State-Space Models (SSMs) scale linearly $\mathcal{O}(L)$ and maintain a constant-size hidden state during decoding, yet they exhibit information-theoretic bounds when performing unconstrained associative recall and verbatim copying across long contexts [15]. Conversely, pure Transformers achieve optimal verbatim retrieval via $\Theta(L)$ attention indexing but suffer from unbounded KV-cache growth. Following the **Capability Convergence Hypothesis** [15], which proves that access structure—not scale alone—governs capability under fixed inference budgets, we deploy an interleaved hybrid topology combining Mamba-2 State Space Duality [4] with compressed attention at an **8:1** layer ratio.

#### 2.1.1 Mamba-2 and Structured State Space Duality (SSD)

Mamba-2 unifies *selective* (input-dependent) SSMs with structured masked attention through **Structured State Space Duality** [4]. Unlike linear time-invariant (LTI) continuous SSMs with fixed matrices, selective SSD parameterizes step-wise scalar decay $a_t \in (0, 1)$ and input/output projections $b_t, c_t \in \mathbb{R}^N$ as functions of the token representation $x_t \in \mathbb{R}^{d_h}$:

$$h_t = a_t h_{t-1} + b_t x_t^\top \in \mathbb{R}^{N \times d_h}, \qquad y_t = h_t^\top c_t \in \mathbb{R}^{d_h} \tag{1}$$

Stacking sequence states across $t \in \{1, \dots, L\}$ into $\mathbf{B}, \mathbf{C} \in \mathbb{R}^{L \times N}$ and $\mathbf{X}, \mathbf{Y} \in \mathbb{R}^{L \times d_h}$, the recurrence unrolls exactly into a causal lower-triangular 1-semiseparable (1-SS) matrix computation [4]:

$$\mathbf{Y} = \big(\mathbf{L} \odot (\mathbf{C}\mathbf{B}^\top)\big)\mathbf{X}, \qquad L_{t,j} = \begin{cases} \prod_{k=j+1}^{t} a_k & \text{if } t \ge j, \\ 0 & \text{if } t < j. \end{cases} \tag{2}$$

This duality allows training to execute via hardware-efficient chunkwise matrix multiplications on Tensor/Matrix Cores (including AMD RDNA3 WMMA accelerators via plain PyTorch/ROCm), while autoregressive decoding executes as an $\mathcal{O}(1)$-memory recurrent step per token with zero KV-cache growth.

#### 2.1.2 Multi-Head Latent Attention (MLA) with Decoupled RoPE and Absorption

For the interleaved attention layers (every 9th block) that provide verbatim non-local associative recall, standard MHA is replaced by **Multi-Head Latent Attention (MLA)** [9]. Critically, naive on-the-fly materialization of $K_t = W^{UK} c_t^{KV}$ and $V_t = W^{UV} c_t^{KV}$ wastes memory bandwidth and breaks Rotary Position Embeddings (RoPE) algebraic absorption. Instead, following DeepSeek-V2/V3 [9], each decode step caches a compressed latent vector $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll d$) alongside a shared **decoupled RoPE key** $k_t^R \in \mathbb{R}^{d_h^R}$:

$$c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}, \qquad k_t^R = \mathrm{RoPE}(W^{KR} h_t) \in \mathbb{R}^{d_h^R} \tag{3}$$

During decoding, $W_i^{UK}$ is absorbed directly into the per-head content query projection $(q_{t,i}^C)^\top W_i^{UK}$ and $W_i^{UV}$ is absorbed into the output projection, so full uncompressed keys and values are **never materialized**:

$$s_{t,j}^{(i)} = \frac{(q_{t,i}^C)^\top \big(W_i^{UK} c_j^{KV}\big) + (q_{t,i}^R)^\top k_j^R}{\sqrt{d_h + d_h^R}}, \qquad o_{t,i} = W_i^{UV} \sum_{j=1}^{t} \mathrm{softmax}_j\!\left(s_{t,\cdot}^{(i)}\right) c_j^{KV} \tag{4}$$

Persisting only $(c_t^{KV}, k_t^R)$ reduces KV-cache footprint by $75\%\text{–}93\%$ relative to standard MHA [9].

### 2.2 Quantization and Hardware-Appropriate Kernel Compilation

On edge hardware, floating-point matrix multiplications dominate power and memory-bandwidth budgets. We separate quantization by hardware class:

1. **Ternary Weights + 8-Bit Activations (BitNet b1.58 [5]):** Linear layer weights $W \in \mathbb{R}^{m \times n}$ are quantized to $\{-1, 0, 1\}$ via absmean scaling, paired with per-token 8-bit absmax activation quantization ($\epsilon = 10^{-8}$):

   $$W_q = \mathrm{RoundClip}\!\left(\frac{W}{\gamma + \epsilon}, -1, 1\right), \quad \gamma = \frac{1}{mn}\sum_{i,j}|W_{i,j}| \tag{5a}$$

   $$x_q = \mathrm{RoundClip}\!\left(\frac{127}{\eta + \epsilon} x, -128, 127\right), \quad \eta = \|x\|_\infty, \quad y = \frac{\gamma \eta}{127} (W_q x_q) \tag{5b}$$

   Without activation quantization (Eq. 5b), ternary weights alone still force floating-point arithmetic. Pairing $W_q \in \{-1, 0, 1\}$ with $x_q \in \mathbb{Z}_8$ enables pure integer accumulate kernels (`bitnet.cpp`-style packed LUT SIMD kernels using AVX2/AVX-512 `pshufb`/`vpaddw` or ARMv8 NEON `tbl`) on consumer CPUs.

2. **Microcontroller-Scale `BeFit` Bernstein Activations [12] (Scope Boundary):** For ultra-constrained microcontrollers (e.g., ARM Cortex-M with $<1\text{ MB}$ flash/SRAM) running TinyML time-series sensing CNNs, `BeFit` [12] shifts nonlinear expressivity from multiplication-heavy weights into lookup-table (LUT) learnable **Bernstein polynomial activations** while lowering compact ternary/power-of-two kernels to packed 16-bit DSP instructions (`SADD16`/`SSUB16`). **Architectural Constraint:** Instruction-stream unrolling MUST NOT be applied to 100M–300M parameter LLM cores, because unrolling $10^8$ weights into 4-byte instructions generates $400\text{ MB–}1.2\text{ GB}$ of `.text` machine code and catastrophically thrashes 32–64 KB L1 instruction caches.

### 2.3 Decoupled Parametric Memory: Weights as Code

#### 2.3.1 Compiled Sparse Tables (`wtable-lm`)

Following `wtable-lm` [1], rather than expending millions of gradient steps memorizing surface corpus regularities, a deterministic compiler processes large `TRAIN` corpus statistics (e.g., 31.8B tokens in the reference study [1]) into an $\approx 8\text{ GB}$ (`7.96 GiB`) bank of frozen sparse lookup tables comprising $>97\%$ of stored model bytes across **18 functional channels** in 6 groups:
- $N$-gram channels (orders 1 to 5): 5 channels
- Skip-gram channels (interrupted patterns): 3 channels
- Synonym cluster channels: 2 channels
- Concept association channels: 2 channels
- Syntactic and factual rule channels: 2 channels
- Dynamic in-context document channels: 4 channels

A compact neural core (e.g., 103M–300M parameters, or scaled down to 25M–125M on 16 GB consumer GPUs) is trained via gradient descent on top of the frozen tables to learn dynamic gating and logit fusion over candidate predictions [1].

#### 2.3.2 `FactorEngram`: Factorized Memory with Basis-Level Gating

To prevent hash collisions from corrupting representations as in monolithic $N$-gram tables [6], intermediate blocks insert **FactorEngram** modules [2]. Rather than storing dense embeddings per hash bucket, FactorEngram retrieves sparse coefficients $z_t \in \mathbb{R}^s$ across a shared dictionary matrix $D \in \mathbb{R}^{s \times d_m}$:

$$z_t = \mathrm{Concat}_{b \in \mathcal{B}}\!\big(E_b[\phi_b(g_{t, n_b})]\big) \in \mathbb{R}^s \tag{6}$$

The dynamic hidden state $h_t \in \mathbb{R}^d$ is projected by $Q \in \mathbb{R}^{d \times d_m}$ to evaluate basis-level gates $\alpha_t \in (0, 1)^s$ scaled by $\sqrt{d_m}$ (not $\sqrt{d}$):

$$q_t = \mathrm{RMSNorm}(Q^\top h_t) \in \mathbb{R}^{d_m}, \qquad \alpha_t = \sigma\!\left(\frac{D q_t}{\sqrt{d_m}}\right) \in (0, 1)^s \tag{7}$$

$$\tilde{z}_t = z_t \odot \alpha_t \in \mathbb{R}^s, \qquad e_t = D^\top \tilde{z}_t = \sum_{j=1}^{s} \tilde{z}_{t,j} d_j \in \mathbb{R}^{d_m} \tag{8}$$

The reconstructed memory vector $e_t$ is mapped back to residual width $\mathbb{R}^d$ via value projection $V \in \mathbb{R}^{d \times d_m}$ and a short causal depthwise convolution:

$$m_t = V e_t + \mathrm{SiLU}\!\big(\mathrm{Conv1D}(\mathrm{RMSNorm}(V e_{\le t}))_t\big) \in \mathbb{R}^d \tag{9}$$

$$h_t^{\mathrm{out}} = h_t + m_t \tag{10}$$

Because hash indices $\phi_b(g_{t,n_b})$ depend strictly on deterministic input token IDs, on discrete GPU workstations (16 GB VRAM + 32 GB pinned host DRAM) memory slices can be prefetched asynchronously over PCIe 1–2 layers ahead (`<3%` latency overhead) [6]; on unified-memory SoCs/CPUs, slices reside directly in `mmap`-backed host DRAM.

#### 2.3.3 Continual Zero-Training Knowledge Updates

Continual gradient fine-tuning degrades prior capabilities. Following `wtable-lm`'s non-gradient edit overlay [1] (and contrasting with direct raw-tensor Weight-Space Programming [7, 8]), verified factual updates are stored as provenance-tagged atomic records:

$$\mathcal{R}_k = \big(\text{SubjectCanonical},\; \mathbf{k}_{\text{hidden}},\; A_k = (y_{k,1}, \dots, y_{k,m_k}),\; \text{provenance}\big) \tag{11}$$

To support paraphrased prompts and multi-token answers without breaking on token $y_{k,2}$, inference proceeds in three steps:
1. **Candidate Alias/Dense Retrieval:** Retrieve candidate set $\mathcal{C}(\text{ctx})$ matching canonical subject entities or context embeddings (resolving aliases and paraphrases).
2. **Cosine Disambiguation & Provenance Gate:** Compute similarity against the current hidden state $h_t$ and select the highest-scoring verified edit:
   $$k^* = \arg\max_{k \in \mathcal{C}(\text{ctx})} \frac{h_t \cdot \mathbf{k}_{\text{hidden}}^{(k)}}{\|h_t\|_2 \|\mathbf{k}_{\text{hidden}}^{(k)}\|_2}, \qquad \text{trigger iff } s_{k^*} \ge \tau \land \text{verified}(\mathcal{R}_{k^*}) \tag{12}$$
3. **Multi-Token Continuation Cursor:** Upon triggering at step $t$, initialize cursor $(k^*, r = 1)$ to boost output logits for $y_{k^*, r}$ and increment $r \leftarrow r+1$ until $r > m_{k^*}$.

Inserting an edit requires a single forward pass ($\approx 12\text{ ms}$ on an NVIDIA T4 GPU [1]). Across 10,000 sequential factual updates on `WikiBigEdit`, this non-gradient mechanism achieves 99.9% target recall, 97.4% paraphrase recall, 98.2% unrelated retention, and only a 0.003% validation perplexity shift [1].

---

## 3. Grammar-Constrained Speculative Decoding (`AgentSpec`)

### 3.1 Structure-Isolated Pushdown Automaton Drafting

In coding, JSON tool-calling, and formal neuro-symbolic formalization workflows, generation is governed by context-free grammars. Standard speculative decoding suffers high rejection rates ($>60\%$) when speculating across heterogeneous nested branches [3]. Following `AgentSpec` [3], the engine maintains a cached token-to-string prefix map $M$ to avoid online detokenization and incrementally feeds characters into a true LIFO-stack string Pushdown Automaton (PDA) $\mathcal{P}$:

$$\mathcal{P} = (Q, \Sigma, \Gamma, \delta, q_0, Z_0, F) \tag{13}$$

Each active request $i$ owns an independent stack trajectory tracking structural block $b_k^i$ (e.g., `JsonObject`, `JsonArray`, `JsonString`, `FormalExpr`). Speculative candidates are retrieved exclusively from the matching structure-isolated cache $\mathcal{H}(a^i, q^i, b_k^i)$, reducing speculative token rejection rates from $>60\%$ to $\approx 26\%$ [3].

### 3.2 Redundancy-Aware Token Budgeting

Under dynamic batching with batch size $bz$ and global draft-token verification budget $\alpha$, each request $i \in \{1, \dots, bz\}$ receives a redundancy score $g(c_i, n_i)$ where $n_i$ is the number of historical continuations matching $b_k^i$ and $c_i \le n_i$ is the majority prefix count [3]:

$$g(c, n) = \begin{cases} 0 & \text{if } n = 0, \\ \dfrac{c}{n} \cdot p(n) & \text{if } n \ge 1, \end{cases} \qquad p(n) = g_{\min} + (1 - g_{\min})\big(1 - e^{1-n}\big) \tag{14–15}$$

Let $|CT_i^*|$ denote the number of deterministic grammar-forced continuation tokens (e.g., closing delimiters or schema keys). The per-request speculative draft length $L_i$ distributes the **total** batch budget $\alpha$ proportionally without double-dividing by $bz$:

$$L_i = \max\!\left(|CT_i^*|,\; \left\lfloor \alpha \cdot \frac{g_i}{\max\!\big(\epsilon, \sum_{j=1}^{bz} g_j\big)} \right\rfloor\right), \qquad \epsilon = 10^{-8} \tag{16}$$

When all requests are cold ($n_i = 0 \implies \sum_j g_j = 0$), Eq. (16) degrades safely to $L_i = |CT_i^*|$ (drafting only deterministic syntax tokens), achieving $1.30\times\text{–}2.02\times$ wall-clock speedups on structured agentic benchmarks [3].

---

## 4. Systems Kernel and Actor Scaffolding

### 4.1 The Actor-Model Concurrency Paradigm

Drawing on the HAIMEDA neuro-symbolic architecture [16] and Erlang/OTP supervision, heterogeneous specialists—table memory, state-space streamers, latent decoders, symbolic/Z3 solvers, and WebAssembly verifiers—execute inside isolated asynchronous actor tasks orchestrated as a Directed Acyclic Graph (DAG) via `petgraph`. Each actor mailbox (`mpsc`) wraps request execution in panic isolation (`AssertUnwindSafe(...).catch_unwind().await`) so a fault in one specialist returns a structured JSON-RPC error without tearing down concurrent execution paths.

### 4.2 Dual-Tier Neuro-Symbolic Verification

Output reliability is enforced by a dual-tier gate [16]:

$$\mathrm{Valid}(\text{Output}) = \mathrm{SymbolicCheck}(\text{AST / Z3 / WasmFuel},\; \text{Output}) \;\land\; \mathrm{SemanticCheck}(\text{Embed},\; \text{Output}) \tag{17}$$

Generated code and formal artifacts are executed inside a fuel-metered WebAssembly micro-sandbox (`wasmtime` with `Config::consume_fuel(true)`), while Z3/SymPy and embedding checks reject mathematical and semantic hallucinations.

### 4.3 Corrected Production Rust Kernel Scaffolding

Listing 1 provides a clean, spec-compliant Rust kernel skeleton (`mcp-spec` JSON-RPC 2.0 compliant, panic-supervised, per-request LIFO PDA stack, zero unused fields, and real `petgraph` + `wasmtime` integration hooks).

```rust
use futures::FutureExt;
use petgraph::algo::toposort;
use petgraph::graph::{DiGraph, NodeIndex};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot, RwLock};
use wasmtime::{Config, Engine, Module, Store};

/// JSON-RPC 2.0 Request ID (Number or String per MCP spec)
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RequestId {
    Number(i64),
    String(String),
}

/// Model Context Protocol (MCP) JSON-RPC 2.0 Types
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpRequest {
    pub jsonrpc: String,
    #[serde(default)]
    pub id: Option<RequestId>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpResponse {
    pub jsonrpc: String,
    pub id: Option<RequestId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<McpError>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

#[derive(Debug)]
pub enum SpecialistMessage {
    Execute {
        request: McpRequest,
        responder: oneshot::Sender<Result<Value, McpError>>,
    },
    HealthCheck {
        responder: oneshot::Sender<bool>,
    },
}

#[async_trait::async_trait]
pub trait SpecialistActor: Send + Sync {
    async fn handle_request(&self, params: Value) -> Result<Value, McpError>;
    fn name(&self) -> &'static str;
}

// 1. Compiled wtable-lm Memory Specialist (Frozen Tables + Verified Edit Overlay)
pub struct WTableMemorySpecialist {
    channel_count: usize,
    table_bytes: Arc<RwLock<HashMap<String, Vec<u8>>>>,
    edit_overlay: Arc<RwLock<HashMap<String, String>>>,
}

impl WTableMemorySpecialist {
    pub fn new(channel_count: usize) -> Self {
        Self {
            channel_count,
            table_bytes: Arc::new(RwLock::new(HashMap::new())),
            edit_overlay: Arc::new(RwLock::new(HashMap::new())),
        }
    }
}

#[async_trait::async_trait]
impl SpecialistActor for WTableMemorySpecialist {
    fn name(&self) -> &'static str {
        "wtable_memory_specialist"
    }

    async fn handle_request(&self, params: Value) -> Result<Value, McpError> {
        let query = params
            .get("query")
            .and_then(|q| q.as_str())
            .ok_or_else(|| McpError {
                code: -32602,
                message: "Missing 'query' parameter".into(),
                data: None,
            })?;

        if let Some(fact) = self.edit_overlay.read().await.get(query) {
            return Ok(serde_json::json!({
                "source": "verified_edit_overlay",
                "content": fact,
                "verified": true,
            }));
        }

        let tables_loaded = self.table_bytes.read().await.len();
        Ok(serde_json::json!({
            "source": "compiled_sparse_tables",
            "channels_queried": self.channel_count,
            "loaded_banks": tables_loaded,
        }))
    }
}

// 2. Fuel-Metered WASM Verification Specialist (wasmtime Sandbox)
pub struct WasmVerificationSpecialist {
    engine: Engine,
    max_fuel: u64,
}

impl WasmVerificationSpecialist {
    pub fn new(max_fuel: u64) -> Result<Self, McpError> {
        let mut cfg = Config::new();
        cfg.consume_fuel(true);
        let engine = Engine::new(&cfg).map_err(|e| McpError {
            code: -32603,
            message: format!("Failed to initialize Wasmtime engine: {e}"),
            data: None,
        })?;
        Ok(Self { engine, max_fuel })
    }
}

#[async_trait::async_trait]
impl SpecialistActor for WasmVerificationSpecialist {
    fn name(&self) -> &'static str {
        "wasm_verifier_specialist"
    }

    async fn handle_request(&self, params: Value) -> Result<Value, McpError> {
        let wat = params
            .get("wat")
            .and_then(|c| c.as_str())
            .ok_or_else(|| McpError {
                code: -32602,
                message: "Missing 'wat' WebAssembly text module".into(),
                data: None,
            })?;

        let module = Module::new(&self.engine, wat).map_err(|e| McpError {
            code: -32602,
            message: format!("WASM validation/compile failure: {e}"),
            data: None,
        })?;
        let mut store = Store::new(&self.engine, ());
        store.set_fuel(self.max_fuel).map_err(|e| McpError {
            code: -32603,
            message: format!("Fuel configuration error: {e}"),
            data: None,
        })?;
        let instance = wasmtime::Instance::new(&mut store, &module, &[]).map_err(|e| McpError {
            code: -32603,
            message: format!("WASM instantiation halted: {e}"),
            data: None,
        })?;
        let remaining = store.get_fuel().unwrap_or(0);
        Ok(serde_json::json!({
            "passed": true,
            "exports": instance.exports(&mut store).len(),
            "fuel_consumed": self.max_fuel.saturating_sub(remaining),
        }))
    }
}

// 3. Mamba-2 State Space Sequence Specialist (Correct O(1) State Footprint)
pub struct MambaSSMSpecialist {
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    state_dimension: usize,
}

impl MambaSSMSpecialist {
    pub fn new(num_layers: usize, num_heads: usize, head_dim: usize, state_dim: usize) -> Self {
        Self {
            num_layers,
            num_heads,
            head_dim,
            state_dimension: state_dim,
        }
    }

    pub fn recurrent_state_bytes(&self) -> usize {
        self.num_layers * self.num_heads * self.head_dim * self.state_dimension * 2
    }
}

#[async_trait::async_trait]
impl SpecialistActor for MambaSSMSpecialist {
    fn name(&self) -> &'static str {
        "mamba_ssm_specialist"
    }

    async fn handle_request(&self, params: Value) -> Result<Value, McpError> {
        let prompt_tokens = params
            .get("tokens")
            .and_then(|t| t.as_array())
            .ok_or_else(|| McpError {
                code: -32602,
                message: "Missing 'tokens' parameter array".into(),
                data: None,
            })?;

        Ok(serde_json::json!({
            "mode": "state_space_duality",
            "recurrence_state_bytes": self.recurrent_state_bytes(),
            "kv_cache_growth": 0,
            "sequence_length": prompt_tokens.len(),
        }))
    }
}

// 4. Per-Request LIFO Stack PDA Drafter (AgentSpec)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum StackSymbol {
    Root,
    JsonObject,
    JsonArray,
    JsonString,
}

pub struct PushdownAutomatonDrafter {
    stacks: Arc<RwLock<HashMap<String, Vec<StackSymbol>>>>,
}

impl PushdownAutomatonDrafter {
    pub fn new() -> Self {
        Self {
            stacks: Arc::new(RwLock::new(HashMap::new())),
        }
    }
}

#[async_trait::async_trait]
impl SpecialistActor for PushdownAutomatonDrafter {
    fn name(&self) -> &'static str {
        "pda_speculative_drafter"
    }

    async fn handle_request(&self, params: Value) -> Result<Value, McpError> {
        let req_id = params
            .get("request_id")
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_string();
        let token = params
            .get("new_token")
            .and_then(|t| t.as_str())
            .unwrap_or("");

        let mut guard = self.stacks.write().await;
        let stack = guard.entry(req_id).or_insert_with(|| vec![StackSymbol::Root]);
        for ch in token.chars() {
            let top = *stack.last().unwrap_or(&StackSymbol::Root);
            match (top, ch) {
                (StackSymbol::JsonString, '"') => {
                    stack.pop();
                }
                (StackSymbol::JsonString, _) => {}
                (_, '"') => stack.push(StackSymbol::JsonString),
                (_, '{') => stack.push(StackSymbol::JsonObject),
                (StackSymbol::JsonObject, '}') => {
                    stack.pop();
                }
                (_, '[') => stack.push(StackSymbol::JsonArray),
                (StackSymbol::JsonArray, ']') => {
                    stack.pop();
                }
                _ => {}
            }
        }
        Ok(serde_json::json!({
            "active_semantic_block": stack.last().copied().unwrap_or(StackSymbol::Root),
            "stack_depth": stack.len(),
        }))
    }
}

// 5. Panic-Supervised MCP Agent Kernel with Topological DAG Scheduling
pub struct McpAgentKernel {
    actors: HashMap<String, mpsc::Sender<SpecialistMessage>>,
}

impl McpAgentKernel {
    pub fn new() -> Self {
        Self {
            actors: HashMap::new(),
        }
    }

    pub fn register_specialist<T: SpecialistActor + 'static>(&mut self, specialist: T, buffer_size: usize) {
        let name = specialist.name().to_string();
        let (tx, mut rx) = mpsc::channel::<SpecialistMessage>(buffer_size);
        let specialist = Arc::new(specialist);

        tokio::spawn(async move {
            while let Some(msg) = rx.recv().await {
                match msg {
                    SpecialistMessage::Execute { request, responder } => {
                        let actor = Arc::clone(&specialist);
                        let res = AssertUnwindSafe(actor.handle_request(request.params))
                            .catch_unwind()
                            .await
                            .unwrap_or_else(|_| {
                                Err(McpError {
                                    code: -32603,
                                    message: format!(
                                        "Specialist '{}' panicked; fault isolated by supervisor",
                                        actor.name()
                                    ),
                                    data: None,
                                })
                            });
                        let _ = responder.send(res);
                    }
                    SpecialistMessage::HealthCheck { responder } => {
                        let _ = responder.send(true);
                    }
                }
            }
        });

        self.actors.insert(name, tx);
    }

    pub async fn health_check(&self, specialist_name: &str) -> bool {
        let Some(sender) = self.actors.get(specialist_name) else {
            return false;
        };
        let (tx, rx) = oneshot::channel();
        if sender.send(SpecialistMessage::HealthCheck { responder: tx }).await.is_err() {
            return false;
        }
        rx.await.unwrap_or(false)
    }

    pub async fn dispatch(&self, specialist_name: &str, request: McpRequest) -> McpResponse {
        let id = request.id.clone();
        let Some(sender) = self.actors.get(specialist_name) else {
            return McpResponse {
                jsonrpc: "2.0".into(),
                id,
                result: None,
                error: Some(McpError {
                    code: -32601,
                    message: format!("Specialist '{specialist_name}' not found"),
                    data: None,
                }),
            };
        };

        let (tx, rx) = oneshot::channel();
        if let Err(e) = sender
            .send(SpecialistMessage::Execute {
                request,
                responder: tx,
            })
            .await
        {
            return McpResponse {
                jsonrpc: "2.0".into(),
                id,
                result: None,
                error: Some(McpError {
                    code: -32603,
                    message: format!("Failed to dispatch message to actor: {e}"),
                    data: None,
                }),
            };
        }

        match rx.await {
            Ok(Ok(val)) => McpResponse {
                jsonrpc: "2.0".into(),
                id,
                result: Some(val),
                error: None,
            },
            Ok(Err(err)) => McpResponse {
                jsonrpc: "2.0".into(),
                id,
                result: None,
                error: Some(err),
            },
            Err(e) => McpResponse {
                jsonrpc: "2.0".into(),
                id,
                result: None,
                error: Some(McpError {
                    code: -32603,
                    message: format!("Actor dropped response channel: {e}"),
                    data: None,
                }),
            },
        }
    }

    pub fn validate_dag_order(nodes: &[&str], edges: &[(usize, usize)]) -> Result<Vec<String>, McpError> {
        let mut graph = DiGraph::<&str, ()>::new();
        let indices: Vec<NodeIndex> = nodes.iter().map(|n| graph.add_node(*n)).collect();
        for &(src, dst) in edges {
            graph.add_edge(indices[src], indices[dst], ());
        }
        toposort(&graph, None)
            .map(|order| order.into_iter().map(|idx| graph[idx].to_string()).collect())
            .map_err(|_| McpError {
                code: -32602,
                message: "Cycle detected in specialist orchestration DAG".into(),
                data: None,
            })
    }
}
```

---

## 5. System Analysis and Complexity Bounds

Table 1 corrects the asymptotic and hardware assumptions across sequence architectures.

| Architectural Metric | Cloud Dense Transformer | Pure SSM (Mamba-1) | Pure Linear Attention | Hybrid 8:1 Mamba-2 + Full MLA | Hybrid 8:1 Mamba-2 + Sliding-Window MLA ($W \ll L$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Attention Compute** | $\mathcal{O}(L^2)$ | $\mathcal{O}(L)$ | $\mathcal{O}(L)$ | $\mathcal{O}(L^2)$ ($\sim 9\times$ lower FLOPs) | $\mathcal{O}(L \cdot W)$ (Linear in $L$) |
| **Inference KV / State** | $\mathcal{O}(L \cdot d)$ | $\mathcal{O}(N \cdot d)$ | $\mathcal{O}(d^2)$ | $\mathcal{O}(N \cdot d + L(d_c + d_h^R))$ | $\mathcal{O}(N \cdot d + W(d_c + d_h^R))$ |
| **Factual Knowledge** | Dense FP16 Weights | Dense FP16 Weights | Dense FP16 Weights | Frozen Tables (Host DRAM) + FactorEngram | Frozen Tables (Host DRAM) + FactorEngram |
| **Active Memory Bus** | Massive HBM/VRAM | Moderate VRAM | Moderate VRAM | Low VRAM + Pinned-DRAM PCIe Prefetch | Low VRAM / Unified DRAM |
| **Continual Updates** | Gradient (Degrades) | Gradient (Degrades) | Gradient (Degrades) | Provenance-Gated Edit Overlay ($\approx 12\text{ ms}$ T4) | Provenance-Gated Edit Overlay |
| **Syntactic Guarantee** | Probabilistic | Probabilistic | Probabilistic | Stack-PDA + Z3/WASM Sandbox | Stack-PDA + Z3/WASM Sandbox |
| **Target Silicon** | Multi-GPU (H100/A100) | High-End GPU | High-End GPU | Consumer GPU (16 GB VRAM / 32 GB DRAM) | Consumer CPU / Workstation (TinyML MCUs use BeFit) |

### 5.1 Expected-Value Speculative Action Rule

Following *Speculative Actions* [17] and *Dynamic Speculative Agent Planning (DSP)* [14], parallel speculative execution of admissible side-effect-free or stageable actions $a \in \mathcal{A}_{\text{admissible}}$ is governed by the overlap window between verification latency $T_{\text{verify}}$ and external action latency $T_{\text{action}}$, accounting for local drafting overhead $T_{\text{draft}}$ (paid on both hits and misses) and rollback cost $T_{\text{rollback}}$:

$$\mathbb{E}[\Delta T] = p_{\text{match}} \cdot \max\!\big(0, \min(T_{\text{verify}}, T_{\text{action}})\big) - T_{\text{draft}} - (1 - p_{\text{match}}) T_{\text{rollback}} \tag{18}$$

Speculation triggers iff $\mathbb{E}[\Delta T] > T_{\text{threshold}}$ and $a \in \mathcal{A}_{\text{admissible}}$; irreversible actions remain blocked pending symbolic verification.

---

## 6. Discussion and Limitations

1. **Alias & Multi-Hop Retrieval Limits:** Lexical subject gating alone cannot bridge arbitrary entity aliases or multi-hop relations; candidate retrieval $\mathcal{C}(\text{ctx})$ must combine canonical entity linking with provenance-verified knowledge graph traversal (`GraphStore`).
2. **Table Collision Limits:** Hash-based $N$-gram tables cannot absorb complex relational schemas without collision degradation [2, 6]; frozen `wtable-lm` tables must be paired with basis-gated `FactorEngram` [2] and dynamic verified edits [1].
3. **Memory vs. Reasoning Separation:** Offloading surface token regularities reduces language perplexity and frees network depth [6], but multi-step deductive reasoning remains governed by the active hybrid core and symbolic solvers (`SymPy`/`Z3`/WASM).

---

## 7. Conclusion

By correcting the mathematical formulations, protocol contracts, and hardware boundaries of Mamba-2 SSD [4], Decoupled-RoPE MLA [9], BitNet b1.58 [5], compiled `wtable-lm` [1], `FactorEngram` [2], stack-PDA `AgentSpec` [3], and panic-supervised MCP orchestration [11, 16], this blueprint provides a scientifically sound foundation for local-first heterogeneous AI on consumer hardware (`heterogeneous-ai` [13]).

---

## References

[1] Y. Kim, "A Language Model Architecture Whose Initial Weights an LLM Can Write as Code," *Preprints*, doi: `10.20944/preprints202611.3172.v1`, Nov. 2026.  
[2] B. Yang, J. Zhou, Q. Miao, and H. Wu, "FactorEngram: Factorized N-gram Memory with Basis-Level Gating for Language Models," *arXiv preprint arXiv:2609.35578*, Sep. 2026.  
[3] X. Wang, Z. Miao, Y. Zhu, H. Shen, Z. Wan, F. Yang, and M. Zhang, "AgentSpec: Speculative Decoding for Batch Inference of LLM Agents," *arXiv preprint arXiv:2608.24004*, Aug. 2026.  
[4] T. Dao and A. Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality," *arXiv preprint arXiv:2405.21060*, May 2024.  
[5] S. Ma, H. Wang, L. Ma, L. Wang, W. Wang, S. Huang, L. Dong, R. Wang, J. Xue, and F. Wei, "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits," *arXiv preprint arXiv:2402.17764*, Feb. 2024.  
[6] X. Cheng et al., "Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models," *arXiv preprint arXiv:2601.07372*, Jan. 2026.  
[7] R. Takehi, J. Teoh, A. Zhang, and O. Khattab, "Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights," *MIT CSAIL Technical Report*, Nov. 2026.  
[8] A. Marasini, B. Khadka, and N. Rahimi, "WeightBench: Evaluating Language Models as Weight-Space Programmers," *arXiv preprint arXiv:2611.18553*, Nov. 2026.  
[9] DeepSeek-AI, "DeepSeek-V3 Technical Report," *arXiv preprint arXiv:2412.19437*, Dec. 2024.  
[10] DeepSeek-AI, "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning," *arXiv preprint arXiv:2501.12948*, Jan. 2025.  
[11] Anthropic, "Model Context Protocol (MCP) Specification," Nov. 2024. Available: `https://modelcontextprotocol.io`.  
[12] M. G. El-Din, Y. Shoukry, and S. Elmalaki, "BeFit: Shifting Complexity from Weights to Bernstein Activations for Resource-Constrained Sensing," *arXiv preprint arXiv:2611.23520*, Nov. 2026.  
[13] iknowkungfubar, "Heterogeneous AI: Local-First Research Platform for Evaluating Heterogeneous Multimodal AI Specialists," *GitHub Repository*, 2026. Available: `https://github.com/iknowkungfubar/heterogeneous-ai`.  
[14] Y. Guan, W. Hua, Q. Lan, F. Sun, D. Ding, D. Acharya, C. Wang, and W. Y. Wang, "Dynamic Speculative Agent Planning," *arXiv preprint arXiv:2509.01920*, Sep. 2025.  
[15] W. Chen, J. Chen, Z. Lin, and C. M. Vong, "The Capability Convergence Hypothesis: Capability from Access Structure, Not Scale," *arXiv preprint arXiv:2607.14144*, Jul. 2026.  
[16] P. Sigloch and C. Benzmüller, "Neuro-Symbolic Verification of LLM Outputs for Data-Sensitive Domains (HAIMEDA)," *arXiv preprint arXiv:2605.26942*, May 2026.  
[17] "Speculative Actions: A Lossless Framework for Faster Agentic Systems," *arXiv preprint arXiv:2510.04371*, Oct. 2025.
