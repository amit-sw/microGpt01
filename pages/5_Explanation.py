from pathlib import Path

import streamlit as st

from app_state import render_nav


render_nav()
st.title("Explanation")
st.caption("Detailed walkthrough of the microgpt_engine implementation.")

engine_path = Path(__file__).resolve().parent.parent / "microgpt_engine.py"

st.markdown(
    """
    `microgpt_engine.py` implements a tiny character-level GPT using plain Python lists and a lightweight autograd tensor (`Value`).

    **High-level flow**

    1. Build model parameters (`wte`, `wpe`, attention and MLP weights).
    2. Train by next-character prediction with cross-entropy loss.
    3. Save weights/config/token metadata into a pickle artifact.
    4. Reload model and run autoregressive sampling for inference.
    """
)

st.subheader("1) Scalar autograd (`Value`)")
st.markdown(
    """
    The `Value` class tracks:
    - `data`: scalar value
    - `grad`: accumulated gradient
    - `_children` + `_local_grads`: graph edges and local derivatives

    Operator overloads (`+`, `*`, `**`, `log`, `exp`, `relu`) build the computation graph.
    Calling `.backward()` performs reverse-mode autodiff over a topological ordering.
    """
)

st.subheader("2) Math helpers")
st.markdown(
    """
    - `_linear(x, w)`: matrix-vector multiply where matrix rows are output neurons.
    - `_softmax_vals(logits)`: softmax in `Value` space (training path, gradient-enabled).
    - `_softmax_floats(logits)`: float softmax (inference path, no autograd).
    - `_rmsnorm(x)`: RMS normalization with epsilon (`1e-5`).
    - `_matrix(...)`: random Gaussian-initialized trainable weights.
    - `_to_float_matrix(...)`: strips `Value` wrappers for model serialization.
    """
)

st.subheader("3) Transformer forward during training: `_gpt_train`")
st.markdown(
    """
    For each token position:
    - Combine token embedding + positional embedding.
    - Apply RMSNorm.
    - For each layer:
      - Pre-norm attention block with Q/K/V projections.
      - Append current K/V into running cache for causal self-attention.
      - Split into heads, compute scaled dot-product attention over cached positions.
      - Merge heads, output projection, residual add.
      - Pre-norm MLP block: `fc1 -> ReLU -> fc2`, residual add.
    - Project to vocabulary logits with `lm_head`.

    Because values are `Value` objects, all operations stay differentiable.
    """
)

st.subheader("4) Training loop: `train_model`")
st.markdown(
    """
    - Reads non-empty lines as training documents.
    - Builds character vocabulary and adds a special BOS/EOS token id (`bos`).
    - Initializes model weights from config (`n_embd`, `n_head`, `n_layer`, `block_size`).
    - Iterates for `num_steps`:
      - Selects a document and forms token ids: `[bos] + chars + [bos]`.
      - Runs token-by-token next-token prediction up to `block_size`.
      - Computes average negative log-likelihood loss.
      - Calls `loss.backward()`.
      - Updates parameters using Adam with linear learning-rate decay.
      - Clears gradients after each update.
    - Serializes a payload with vocabulary, config, float weights, and training metadata.
    """
)

st.subheader("5) Inference path: `_gpt_infer` + `generate_samples`")
st.markdown(
    """
    `_gpt_infer` mirrors transformer math using plain floats for speed.

    `generate_samples`:
    - Loads model payload from pickle.
    - For each requested sample:
      - Starts from `bos` token.
      - Autoregressively predicts next token up to `block_size`.
      - Applies temperature scaling (`logits / temperature`).
      - Samples next token with `random.choices` from softmax probabilities.
      - Stops on `bos` (acts like end token).
    - Returns generated strings.
    """
)

st.subheader("6) Why this is useful")
st.markdown(
    """
    This engine is intentionally compact and explicit, making it easy to understand:
    - how attention caches grow token-by-token,
    - how loss and gradients are built from scalar operations,
    - and how training/inference differ in representation (`Value` vs float).

    It is educational code first, not an optimized production inference/training stack.
    """
)

with st.expander("Show `microgpt_engine.py` source"):
    st.code(engine_path.read_text(), language="python")
