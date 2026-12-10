# Counter-Research RAG

Retrieval-augmented generation for counter-research: given a research claim, it finds arXiv papers that argue against it and writes a counterargument grounded only in those papers.

CIS 5300 course project at Penn, with Sravana Nuti. [Project report](https://drive.google.com/file/d/1wqhRYnFKDgSjhp-dr_i91FFt0HOyzW4-/view?usp=sharing)

## What it does

- Takes a research claim and searches arXiv for papers that argue against it.
- Classifies each candidate paper as supporting, refuting or neutral.
- Downloads the refuting papers and writes a counterargument using only what they say.

## How it works

There are two versions. `counter_research.ipynb` is our first approach: local sentence embeddings with FAISS for retrieval, then a sentiment model to keep papers that lean the opposite way. `counterarg.py` is the full pipeline: OpenAI embeddings and FAISS for retrieval, GPT-4 to judge each paper's stance, PyPDF2 to pull text from the chosen papers, and a final generation step that returns nothing when it can't find evidence.

## Results

From the project report, measured against our strongest baseline (TF-IDF similarity combined with opposite sentiment):

| Metric | Baseline | RAG system |
| --- | --- | --- |
| MRR | 0.25 | 0.58 |
| BERT F1 | 0.53 | 0.69 |
| BLEU | 0.21 | 0.32 |
| ChatGPT Eval | 0.52 | 0.78 |

## Stack

Python, Jupyter, FAISS, Sentence Transformers, Hugging Face Transformers, OpenAI, PyPDF2.

## Run it locally

```bash
git clone https://github.com/anishkganesh/counterarg-research.git
cd counterarg-research
python -m venv .venv && source .venv/bin/activate
pip install jupyter pandas numpy faiss-cpu sentence-transformers transformers torch kaggle
jupyter notebook counter_research.ipynb
```

For the script, also run `pip install requests PyPDF2 scikit-learn tqdm beautifulsoup4 'openai<1'`, set `OPENAI_API_KEY`, then `python counterarg.py`. Both versions need the `Cornell-University/arxiv` metadata file from Kaggle.

## Notes

- The script embeds the whole arXiv metadata set, which takes a lot of memory, time and paid API calls.
- A stance label or a generated counterargument is not proof that a claim is false.
- The evaluation code behind the results table isn't in this repo.
