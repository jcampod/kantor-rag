# Kantor Research System

> A research tool for searching and asking questions about the complete works of
> **J.R. Kantor**, the founder of interbehavioral psychology.

This is the source code for the live app hosted on Hugging Face Spaces:
**https://huggingface.co/spaces/jcampo/kantor-research**

## What it does

You type a research question (in English or Spanish), and the app:

1. Searches across Kantor's indexed works to find the most relevant passages.
2. Filters out low-value matches (title pages, abstracts, duplicates).
3. Asks a language model to write a synthesized, cited answer based only on those passages.
4. Shows the source passages and citations behind the answer, plus a browsable list of the
   indexed works.

## How it's built

| Part | Technology |
|---|---|
| Interface | Gradio |
| Search index | FAISS (stored with the app) |
| Embeddings | `nomic-ai/nomic-embed-text-v1.5` |
| Answer model | Groq — Llama 3.3 70B |
| Hosting | Hugging Face Spaces |

## Running it

The app needs one secret and the search index to be present:

- **`GROQ_API_KEY`** — set as an environment variable (on the Space: *Settings → Variables and
  secrets*).
- A **`database/`** folder next to `app.py` containing the search index
  (`index.faiss`, `index_data.pkl`, and optionally `index_summary.json`).

The `database/` folder is **not** stored in this repository because it's large — it lives with
the Hugging Face Space. To run locally you'd copy that folder in alongside `app.py`, then:

```bash
pip install -r requirements.txt
export GROQ_API_KEY="your-groq-api-key"
python app.py
```

## Notes

- All the works span from 1915 to 1984 and cover Kantor's contributions to interbehavioral
  psychology, psychological linguistics, the philosophy of science, and social psychology.
- This project is for research and educational purposes.
