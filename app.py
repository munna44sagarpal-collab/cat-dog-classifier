"""Streamlit app: next-word generation with a trained LSTM (CampusX DSMP FAQ model)."""
import pickle
from pathlib import Path
from tensorflow.keras.preprocessing.text import Tokenizer

import numpy as np
import streamlit as st

MODEL_DIR = Path(__file__).parent / "model"
DEFAULT_MAX_LEN = 56  # input length used in the notebook; overridden by the model if it reports one

st.set_page_config(page_title="LSTM Next-Word Generator", page_icon="🧠", layout="centered")


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def _classify(obj, found):
    """Sort an unpickled object into 'model' or 'tokenizer' (handles dicts/tuples too)."""
    if hasattr(obj, "texts_to_sequences") and hasattr(obj, "word_index"):
        found["tokenizer"] = obj
    elif hasattr(obj, "predict"):
        found["model"] = obj
    elif isinstance(obj, dict):
        for v in obj.values():
            _classify(v, found)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _classify(v, found)


@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    found = {}

    # 1) Any pickle files in /model (model.pkl, tokenizer.pkl, or one combined file)
    for p in sorted(MODEL_DIR.glob("*.pkl")) + sorted(MODEL_DIR.glob("*.pickle")):
        with open(p, "rb") as f:
            _classify(pickle.load(f), found)

    # 2) Optional: native Keras model file, if you saved one as well
    if "model" not in found:
        for pattern in ("*.keras", "*.h5"):
            for p in MODEL_DIR.glob(pattern):
                from tensorflow.keras.models import load_model
                found["model"] = load_model(p)
                break

    missing = [k for k in ("model", "tokenizer") if k not in found]
    if missing:
        raise FileNotFoundError(
            f"Could not find: {', '.join(missing)}. Put your .pkl file(s) in the 'model/' folder."
        )

    model, tokenizer = found["model"], found["tokenizer"]

    # Sequence length the model expects
    try:
        shape = model.input_shape
        if isinstance(shape, list):
            shape = shape[0]
        max_len = int(shape[1])
    except Exception:
        max_len = DEFAULT_MAX_LEN

    index_to_word = {i: w for w, i in tokenizer.word_index.items()}
    return model, tokenizer, index_to_word, max_len


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------
def pad_pre(seq, max_len):
    """Same as keras pad_sequences(padding='pre', truncating='pre') for a single sequence."""
    seq = seq[-max_len:]
    return np.array([[0] * (max_len - len(seq)) + seq], dtype="int32")


def predict_probs(model, x):
    try:
        out = model.predict(x, verbose=0)
    except TypeError:
        out = model.predict(x)
    return np.asarray(out)[0]


def pick_index(probs, mode, temperature, top_k):
    if mode == "Greedy (most likely word)":
        return int(np.argmax(probs))
    probs = np.asarray(probs, dtype="float64") + 1e-9
    logits = np.log(probs) / max(temperature, 1e-3)
    if top_k and top_k < len(logits):
        cutoff = np.sort(logits)[-top_k]
        logits = np.where(logits < cutoff, -np.inf, logits)
    p = np.exp(logits - np.max(logits))
    p /= p.sum()
    return int(np.random.choice(len(p), p=p))


def generate(seed_text, n_words, mode, temperature, top_k):
    model, tokenizer, index_to_word, max_len = load_artifacts()
    text = seed_text.strip()
    steps = []
    for _ in range(n_words):
        tokens = tokenizer.texts_to_sequences([text])[0]
        if not tokens:
            raise ValueError("None of the words in your input are in the model's vocabulary.")
        probs = predict_probs(model, pad_pre(tokens, max_len))
        idx = pick_index(probs, mode, temperature, top_k)
        word = index_to_word.get(idx)
        if word is None:  # index 0 = padding, nothing to add
            break
        text += " " + word
        steps.append(text)
    return text, steps


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("🧠 LSTM Next-Word Generator")
st.caption("Type a few words and the LSTM completes the sentence, trained on the DSMP 2023 FAQ text.")

try:
    load_artifacts()
except Exception as e:
    st.error(f"Model failed to load: {e}")
    st.stop()

with st.sidebar:
    st.header("Settings")
    n_words = st.slider("Words to generate", 1, 30, 10)
    mode = st.radio("Decoding", ["Greedy (most likely word)", "Sampling (more varied)"])
    temperature, top_k = 1.0, 0
    if mode.startswith("Sampling"):
        temperature = st.slider("Temperature", 0.1, 2.0, 0.8, 0.1)
        top_k = st.slider("Top-k", 1, 50, 10)
    show_steps = st.checkbox("Show word-by-word steps", value=False)

seed = st.text_input("Starting text", value="what is the fee")

if st.button("Generate", type="primary"):
    if not seed.strip():
        st.warning("Please enter some starting text.")
    else:
        try:
            with st.spinner("Generating..."):
                result, steps = generate(seed, n_words, mode, temperature, top_k)
            st.subheader("Result")
            st.success(result)
            if show_steps:
                st.subheader("Steps")
                for i, s in enumerate(steps, 1):
                    st.write(f"{i}. {s}")
        except Exception as e:
            st.error(str(e))
