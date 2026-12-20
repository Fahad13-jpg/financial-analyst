# Financial Filings Analyst

**Live demo: https://financial-analyst-orcin.vercel.app**

The first question after a quiet spell takes longer. It runs on free quotas.

Ask questions about the 2022 annual reports of AMD, American Express, Boeing and PepsiCo
(1,073 PDF pages). Every claim links to the page it came from, and when the reports do not
hold the answer, it says so.

The search and answer pipeline is written in plain Python, without a RAG framework.

```
PDFs -> pages -> chunks -> vectors + keyword index                    (once)

question -> which company? -> meaning search + keyword search -> top 5 chunks
         -> AI suggests up to 3 extra searches -> 2 more chunks each
         -> AI answers from those chunks only -> citations are checked (every time)
```

## Results

How often *all* the evidence needed was found, on 38 answerable questions and 2,731 chunks:

| Search method | Top 5 | Top 10 | MRR@10 |
|---|---|---|---|
| Keyword only (BM25) | 42% | 50% | 0.37 |
| Meaning only (embeddings) | 63% | 71% | 0.47 |
| Hybrid (both, merged) | 74% | 74% | 0.60 |
| Hybrid + reranker | 74% | 74% | 0.59 |
| **Hybrid + company detection + planned searches** | **74%** | **82%** | **0.63** |

With the last method, **31 of 38 answers were correct** (checked by hand against the reference
answers) and all 4 unanswerable questions were refused.

How to read these numbers:

- The last method was designed after looking at failures on these same questions, so expect
  lower scores on new ones. For example, rewording "largest liability in American Express's
  balance sheet" to "American Express's largest liability" led to a wrong answer.
- Five of the 7 wrong answers are about PepsiCo, whose PDF has 503 pages.
- With 38 questions, one question is worth almost 3 points.

## Run it (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env       # then paste your free Gemini key into .env
.venv\Scripts\python -m uvicorn app:app
```

Open http://127.0.0.1:8000. The search index is included, so the PDFs are not needed.

```powershell
.venv\Scripts\python main.py ask "What drove AMD's revenue change in 2022?"
.venv\Scripts\python main.py eval             # compare the search methods
.venv\Scripts\python main.py eval --answers   # write and grade every answer
.venv\Scripts\python -m pytest
```

To rebuild the index, download the PDFs named in `data/documents.json` from
[FinanceBench](https://github.com/patronus-ai/financebench/tree/main/pdfs) into `data/pdfs/`
and run `main.py ingest`. It took about 40 minutes on a dual-core laptop.

## Where things are

| File | Job |
|---|---|
| `rag/load.py`, `rag/chunk.py` | PDF to pages, pages to overlapping chunks |
| `rag/embed.py`, `rag/index.py` | Text to vectors, and storing them |
| `rag/keyword.py` | BM25 keyword search |
| `rag/search.py` | All search methods, and how they are merged |
| `rag/rewrite.py` | Detects the company and plans extra searches |
| `rag/rerank.py` | Optional second model that reorders results |
| `rag/answer.py` | The answering rules and the citation check |
| `rag/gemini.py`, `rag/backup.py` | Gemini, and Groq when Gemini cannot answer |
| `rag/evaluate.py` | The scoring |

## Decisions

- **No vector database.** 2,731 chunks fit in a 4 MB array that is searched in milliseconds.
- **Embeddings on the CPU** (`bge-small-en-v1.5`). The free Gemini limit would have needed three
  days for these reports, and visitors would have shared it.
- **The reranker is off.** It took about 8 seconds per question for 20 chunks on this laptop and
  found evidence for one more question.

## Limits

- Chunks never cross pages, and tables are read as plain text, so some table questions fail.
- Comparing two companies works only when the figure is found for both. "Compare Boeing's and
  AMD's employee numbers" found only Boeing's.
- The citation check proves that a page was retrieved, not that the page supports the claim.
- Free quotas limit how many questions the public demo can answer. When Gemini's daily limit is
  reached, Groq answers instead (`gpt-oss-120b`, then `gpt-oss-20b`), at about one question a minute
  per model. The scores above were measured with Gemini only.
  Groq was tried on 8 of the questions: 7 were right, and it wrongly refused one.

## Test data

42 questions: 24 from [FinanceBench](https://github.com/patronus-ai/financebench) (Patronus AI,
CC BY-NC 4.0, non-commercial use) and 18 written for this project, 4 of them unanswerable. Two
American Express questions were left out because their reference answer is that the metric does
not apply. One Boeing reference answer was corrected, because its signs did not match the report.
