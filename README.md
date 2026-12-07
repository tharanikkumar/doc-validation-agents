# doc-validation-agents

**Fact-checks AI-written insurance claim summaries against the claim file, one statement at a time.**

LLM summaries of claim files read well and are mostly right. The problem is the part that isn't: a transposed amount ($19,450 instead of $18,450), the wrong date, "approved" where the file says "denied", or a detail that appears nowhere in the file. This project splits a summary into statements and labels each one:

| Label | Meaning |
| --- | --- |
| `SUPPORTED` | The claim file states it |
| `CONTRADICTED` | The file states something incompatible: a different amount, date, person or outcome |
| `NOT_FOUND` | The file neither confirms nor contradicts it (a likely hallucination) |

```mermaid
flowchart LR
    S[AI summary] --> A[ClaimSplitter<br/>atomic statements]
    A --> B[EvidenceRetriever<br/>BM25 + FAISS, top 3 passages]
    B --> C[Validator<br/>facts · names · polarity<br/>or Claude NLI]
    C --> D[ReportWriter<br/>PASS / NEEDS REVIEW / FAIL<br/>+ what to fix]
```

Each agent is a LangChain `Runnable`, so the chain supports `invoke`, `batch` and streaming, and the validator can be swapped between the offline rule checker and Claude.

## Example

```text
$ python -m docval check PA-2026-88120 data/summaries/PA-2026-88120.md

PA-2026-88120: FAIL  (supported 78%, {'SUPPORTED': 7, 'CONTRADICTED': 2, 'NOT_FOUND': 0})

[OK ] The other driver, Marcus Hill, was cited for following too closely.
[OK ] Liability was assessed at 100% against Marcus Hill.
[BAD] The total repair cost came to $7,420.
      -> money 7,420 does not match the file: '... bringing the total repair cost to $7,240.'
[BAD] The vehicle was declared a total loss.
      -> the file says the opposite: 'The vehicle was not a total loss.'
...
```

## How the offline validator decides

1. **Retrieve.** Hybrid BM25 + LSA vectors (FAISS), fused with Reciprocal Rank Fusion, return the 3 passages closest to the statement.
2. **Compare facts.** Every amount, number, date (any format) and reference id in the statement must match the passage that best fits it. A different value in that passage means `CONTRADICTED`; a value found nowhere in the file means `NOT_FOUND`.
3. **Check names.** A person the file doesn't know, where the file names someone else in that role, means `CONTRADICTED`.
4. **Check polarity.** approved/denied, covered/excluded, found/not found, and negation mismatches.
5. **Check support.** If not enough of the statement is covered by the file, it's `NOT_FOUND`.

## Results

91 labelled statements from 3 claim files (homeowners water damage, auto collision, workers' comp back injury): 46 supported, 31 contradicted, 14 not in the file. The labels were written before the validator, and the rules were not tuned per statement. Run `python -m docval.evaluate`.

| Validator | Accuracy | Macro F1 | Errors caught | False alarms |
| --- | --- | --- | --- | --- |
| Keyword-overlap baseline | 60.4% | 0.492 | 40.0% | 5 |
| **Fact-checking agents (offline rules)** | **90.1%** | **0.886** | **88.9%** | **2** |

By error type, exact label correct:

| Error type | Baseline | Agents |
| --- | --- | --- |
| Wrong number / amount | 0 / 12 | 11 / 12 |
| Wrong date | 0 / 3 | 3 / 3 |
| Opposite outcome (polarity) | 0 / 11 | 9 / 11 |
| Wrong person / thing | 0 / 5 | 2 / 5 |
| Not in the file | 14 / 14 | 13 / 14 |

The keyword baseline can't detect a single contradiction: a summary with the wrong amount still shares most of its words with the file. The remaining misses need real language understanding (e.g. "*the insured* was cited" when the file says the other driver was). That's what the Claude validator is for: `python -m docval.evaluate --with-claude`.

## Quick start

```bash
git clone https://github.com/tharanikkumar/doc-validation-agents && cd doc-validation-agents
pip install -r requirements.txt

pytest -q                                   # 16 tests, no API key needed
python -m docval.evaluate                   # results above
python -m docval check WC-2026-30561 data/summaries/WC-2026-30561.md
streamlit run app.py                        # reviewer UI

export ANTHROPIC_API_KEY=...                # optional: Claude as the validator
python -m docval check WC-2026-30561 data/summaries/WC-2026-30561.md --validator claude
```

### Docker

```bash
docker build -t doc-validation-agents .
docker run -p 8501:8501 -e ANTHROPIC_API_KEY doc-validation-agents
```

## Project layout

```
docval/
  facts.py      amounts, numbers, dates, ids, names, negation, antonym pairs
  sources.py    evidence units (sentences, table rows) and hybrid BM25 + FAISS retrieval
  agents.py     splitter, retriever, rule / Claude / keyword validators, report writer, LangChain chain
  evaluate.py   accuracy, macro F1, errors caught, per-error-type breakdown
app.py          Streamlit reviewer UI
data/
  cases/        3 claim files
  summaries/    AI-style summaries with planted errors
  labels/       91 labelled statements
```

## Limitations

- The rule validator checks facts, not meaning. Swapped roles and paraphrased outcomes need the Claude validator.
- Bare years (e.g. "in 2021") are treated as context, not as facts to compare.
- One known false alarm in the demo: "water damage occurred on 14 March 2026 while he was travelling". The closest passage by wording is about the trip, which carries a different date.
