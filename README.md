# Neural Machine Translation Evaluation

This project compares specialized OPUS-MT models with the multilingual NLLB-200 model for English-to-Spanish, French, and German translation. It evaluates both systems on the FLORES+ devtest set using BLEU and chrF, with statistical comparisons, bootstrap confidence intervals, and manual error analysis.

Run the interactive app with:

```bash
pip install -r requirements.txt
streamlit run app.py
