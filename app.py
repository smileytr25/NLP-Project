"""Compare specialized (OPUS-MT) and multilingual (NLLB-200) English-to-X translation.

Run:  streamlit run app.py
"""

from pathlib import Path

import pandas as pd
import sacrebleu
import streamlit as st
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

LANGUAGES = ("spanish", "french", "german")
SPECIALIZED = {
    "spanish": "Helsinki-NLP/opus-mt-en-es",
    "french": "Helsinki-NLP/opus-mt-en-fr",
    "german": "Helsinki-NLP/opus-mt-en-de",
}
MULTILINGUAL = "facebook/nllb-200-distilled-600M"
NLLB_CODES = {"spanish": "spa_Latn", "french": "fra_Latn", "german": "deu_Latn"}


@st.cache_resource(show_spinner="Loading model (first use only)...")
def load(name):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return AutoTokenizer.from_pretrained(name), AutoModelForSeq2SeqLM.from_pretrained(name).to(device).eval()


def translate(text, language, system):
    # Same calls and default generation settings as the evaluation notebook.
    if system == "specialized":
        tokenizer, model = load(SPECIALIZED[language])
        kwargs = {}
    else:
        tokenizer, model = load(MULTILINGUAL)
        tokenizer.src_lang = "eng_Latn"
        kwargs = {"forced_bos_token_id": tokenizer.convert_tokens_to_ids(NLLB_CODES[language])}
    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(model.device)
    output = model.generate(**inputs, **kwargs)
    return tokenizer.decode(output[0], skip_special_tokens=True)


st.set_page_config(page_title="Specialized vs. Multilingual MT", layout="wide")
st.title("Specialized vs. Multilingual Neural Machine Translation")
st.caption(f"Specialized: Helsinki-NLP OPUS-MT, one model per language pair. Multilingual: {MULTILINGUAL}.")

translate_tab, browse_tab = st.tabs(["Translate", "Browse FLORES+ results"])

with translate_tab:
    source = st.text_area("English sentence", height=110)
    language = st.radio("Target language", LANGUAGES, format_func=str.title, horizontal=True)
    reference = st.text_input("Reference translation (optional)", help="If given, sentence-level BLEU and chrF are shown.")

    if st.button("Translate", type="primary", disabled=not source.strip()):
        with st.spinner("Translating..."):
            st.session_state.result = {
                "reference": reference.strip(),
                "language": language,
                "specialized": translate(source.strip(), language, "specialized"),
                "multilingual": translate(source.strip(), language, "multilingual"),
            }

    if "result" in st.session_state:
        result = st.session_state.result
        for column, system, model_name in zip(
            st.columns(2), ("specialized", "multilingual"), (SPECIALIZED[result["language"]], MULTILINGUAL)
        ):
            with column:
                st.subheader(system.title())
                st.caption(model_name)
                st.info(result[system])
                if result["reference"]:
                    bleu_col, chrf_col = st.columns(2)
                    bleu_col.metric("BLEU", f"{sacrebleu.sentence_bleu(result[system], [result['reference']]).score:.1f}")
                    chrf_col.metric("chrF", f"{sacrebleu.sentence_chrf(result[system], [result['reference']]).score:.1f}")
                else:
                    st.caption("BLEU / chrF unavailable: no reference translation supplied.")

with browse_tab:
    browse_language = st.selectbox("Language", LANGUAGES, format_func=str.title)
    path = Path(f"{browse_language}_sentence_evaluations.csv")
    if not path.exists():
        st.write("Run the evaluation notebook to create the sentence-level results.")
    else:
        df = pd.read_csv(path, keep_default_na=False)
        df["chrf_gap"] = df["specialized_chrf"] - df["multilingual_chrf"]
        order = st.radio("Sort by", ["Specialized much better", "Multilingual much better"], horizontal=True)
        df = df.sort_values("chrf_gap", ascending=order.startswith("Multilingual"))
        pick = st.selectbox("Sentence", df.index[:50], format_func=lambda i: df.at[i, "english"][:100])
        row = df.loc[pick]
        st.markdown(f"**English:** {row.english}")
        st.markdown(f"**Reference:** {row.reference}")
        for column, system in zip(st.columns(2), ("specialized", "multilingual")):
            column.markdown(f"**{system.title()}**: BLEU {row[f'{system}_bleu']:.1f}, chrF {row[f'{system}_chrf']:.1f}")
            column.info(row[f"{system}_translation"])
