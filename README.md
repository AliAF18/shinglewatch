# shinglewatch

**Is your benchmark contaminated? Find exact and near-duplicate overlap between eval sets and training corpora — in one command, with zero dependencies.**

[![tests](https://github.com/AliAF18/shinglewatch/actions/workflows/test.yml/badge.svg)](https://github.com/AliAF18/shinglewatch/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776ab.svg)](pyproject.toml)
[![Zero dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](#design)
[![Companion to Goodhart Radar](https://img.shields.io/badge/companion-goodhart--radar-8b5cf6.svg)](https://github.com/AliAF18/goodhart-radar)

![shinglewatch terminal report on synthetic demo data](assets/demo.svg)

## Why

Benchmark scores only mean something if the benchmark was not in the training data. A model that has seen the eval set during pretraining can score well by memorization rather than generalization, and the leak is often invisible in the aggregate numbers.

ShingleWatch is a small, auditable first-pass scanner for that problem. Point it at an eval file and one or more corpus files, and it tells you which eval documents are **verbatim**, **near-duplicate**, or **partially** present in the corpus — with per-document evidence, no model calls, no network access, and no dependencies beyond the Python standard library.

It pairs with two other tools for trustworthy evals:

- **[Goodhart Radar](https://github.com/AliAF18/goodhart-radar)** watches a coding agent at runtime for reward-hacking moves such as test tampering.
- **[holdout-gap](https://github.com/AliAF18/holdout-gap)** compares visible-test and held-out-test outcomes offline.
- **shinglewatch** audits the data itself: was the eval already in the corpus?

## Quick start

Python 3.9 or newer, nothing to install:

```bash
git clone https://github.com/AliAF18/shinglewatch
cd shinglewatch
python shinglewatch.py examples/eval.jsonl --corpus examples/corpus.jsonl
```

The bundled `examples/` files are **synthetic** (4 invented eval docs and 5 invented corpus docs about ML topics) and only illustrate the output format. The command prints:

```text
SHINGLEWATCH  eval 4 docs | corpus 5 docs | k=8 word shingles
MinHash/LSH: 128 hashes, 32 bands x 4 rows | thresholds: Jaccard >= 0.50, containment >= 0.50

CONTAMINATED  3 of 4 eval docs flagged  (1 verbatim, 1 near, 1 partial)  [########--]  75.0%

  verbatim  eval-0001  containment 1.000  jaccard 1.000  <- train-0002
            evidence (8-gram): "instruction tuning teaches a pretrained language model to"
  near      eval-0002  containment 0.864  jaccard 0.760  <- train-0003
            evidence (8-gram): "chain of thought prompting asks a language model"
  partial   eval-0003  containment 0.714  jaccard 0.375  <- train-0001
            evidence (8-gram): "gradient clipping bounds the norm of each update"

CLEAN  1 eval doc: eval-0004

Signal, not proof: exact n-gram overlap and MinHash/LSH near-duplicates are checked;
paraphrases, translations and reordered text are not detected.
```

To install the `shinglewatch` command:

```bash
pip install .
shinglewatch eval.jsonl --corpus train.jsonl
```

## What the statuses mean

Every eval document gets one status:

| Status | Rule | Reads as |
| --- | --- | --- |
| `verbatim` | **Every** shingle of the eval doc appears in one corpus doc (`containment == 1.0`). | Largest red flag: complete n-gram coverage, even if the corpus doc is much longer (`jaccard` may be low). |
| `near` | No single corpus doc covers all shingles, but an LSH candidate reaches exact `jaccard >= --threshold` (default `0.5`). | Near duplicate: shared text with edits, insertions, or deletions. |
| `partial` | Not verbatim or near, but `containment >= --flag-containment` (default `0.5`). | A large share of the eval doc sits in one corpus doc; likely excerpted or lightly adapted. |
| `clean` | None of the above. | No flagged overlap with the corpus. |

Metrics for the reported match:

- **`containment`** = share of the eval doc's unique k-shingles that occur in the matched corpus doc.
- **`jaccard`** = `|A ∩ B| / |A ∪ B|` of the two shingle sets (exact, not the MinHash estimate).
- **`global_containment`** (JSON only) = share of eval shingles that occur *anywhere* in the corpus, across all corpus docs. Useful when a document is assembled from many sources; status flags remain per corpus doc in v0.1.0.

`verbatim` takes precedence over `near`; `near` takes precedence over `partial`. A `clean` result can still carry a trace overlap in JSON (`containment < --flag-containment`); check `flagged`, not `corpus_id`, to decide.

## Input formats

- **Eval file** (positional argument): JSONL with one object per line, or plain text with one document per non-empty line.
- **Corpus files**: pass `--corpus PATH` once per file (required, repeatable). Same formats as eval.
- **Text field** in JSONL: auto-detected from `text`, `content`, `prompt`, `question`, `document`, `body`, `completion`. Override with `--text-field KEY` (eval) or `--corpus-text-field KEY` (corpus).
- **ID field** in JSONL: auto-detected from `id`, `task_id`, `instance_id`, `doc_id`, `name` (strings or integers). Override with `--id-field KEY` or `--corpus-id-field KEY`. Missing IDs fall back to `eval-0001` / `<corpus-file-stem>-0001`.
- Text is lowercased and tokenized into Unicode alphanumeric words; punctuation, underscores and whitespace are separators.
- Documents with fewer than `k` tokens are skipped and counted as `skipped_short_eval` / `skipped_short_corpus`.
- Malformed JSON, non-object lines, missing text fields, or empty inputs stop the run with a non-zero exit code and a `file:line` message.

Example with custom fields and two corpora:

```bash
python shinglewatch.py eval.jsonl \
  --corpus pretrain.jsonl --corpus finetune.jsonl \
  --text-field question --id-field task_id \
  --corpus-text-field raw_text --corpus-id-field doc_id \
  --json > overlap.json
```

## Usage

```text
usage: shinglewatch [-h] --corpus PATH [--k N] [--hashes N] [--bands B]
                    [--threshold X] [--flag-containment C]
                    [--text-field KEY] [--id-field KEY]
                    [--corpus-text-field KEY] [--corpus-id-field KEY]
                    [--json] [--fail-on-leak] [--version]
                    eval
```

| Option | Default | Meaning |
| --- | ---: | --- |
| `--k N` | `8` | Word shingle size. Lower `k` catches shorter borrowings but increases boilerplate hits; higher `k` (13 is a common choice) is stricter. |
| `--hashes N` | `128` | MinHash signature length (number of universal hash functions). |
| `--bands B` | `32` | LSH bands; rows per band = `N / B` (default 4). `N` must be divisible by `B`. More bands = higher recall, more candidates. |
| `--threshold X` | `0.5` | Minimum **exact** Jaccard similarity for a `near` match. |
| `--flag-containment C` | `0.5` | Minimum containment in one corpus doc for a `partial` match. |
| `--json` | off | Print only the JSON report to stdout. |
| `--fail-on-leak` | off | Exit with code `2` when at least one eval doc is flagged (for CI gates). |
| `--version` | | Print the version and exit. |

Exit codes: `0` success, `1` input/usage/configuration error, `2` leak gate triggered by `--fail-on-leak`.

### CI gate

```bash
python shinglewatch.py eval.jsonl --corpus train.jsonl --fail-on-leak
# exit 2 if any eval doc is verbatim, near, or partial
```

### JSON output

`--json` prints one object with stable key order. Excerpt from the demo, showing the top-level fields and the match for `eval-0002`:

```json
{
  "tool": "shinglewatch",
  "version": "0.1.0",
  "params": {
    "k": 8,
    "hashes": 128,
    "bands": 32,
    "rows": 4,
    "jaccard_threshold": 0.5,
    "containment_threshold": 0.5,
    "minhash_seed": 20261216
  },
  "eval_docs": 4,
  "corpus_docs": 5,
  "skipped_short_eval": 0,
  "skipped_short_corpus": 0,
  "summary": {
    "evaluated": 4,
    "flagged": 3,
    "verbatim": 1,
    "near": 1,
    "partial": 1,
    "clean": 1,
    "flagged_share": 0.75
  },
  "matches": [
    {
      "eval_id": "eval-0002",
      "eval_source": "examples/eval.jsonl",
      "status": "near",
      "flagged": true,
      "containment": 0.8636,
      "jaccard": 0.76,
      "global_containment": 0.8636,
      "corpus_id": "train-0003",
      "corpus_source": "examples/corpus.jsonl",
      "matched_ngram": "chain of thought prompting asks a language model",
      "eval_tokens": 51,
      "corpus_tokens": 51,
      "eval_shingles": 44,
      "corpus_shingles": 44
    }
  ]
}
```

`matches` contains one entry per evaluated eval doc, in input order, with all fields shown above. `flagged` is `status != "clean"`.

## Design

```text
eval docs ──► tokenize ──► k-shingles (blake2b-64) ──┬─► inverted index ──► exact containment vs every corpus doc
                                                     └─► MinHash signature ─► LSH bands ─► candidates
corpus docs ─► tokenize ─► k-shingles ──┬─► postings map (shingle -> corpus docs)
                                        ├─► doc shingle sets (exact Jaccard verification)
                                        └─► MinHash signatures ─► band buckets (candidate index)
```

1. **Shingling.** Each document becomes the set of its word `k`-grams, each hashed with BLAKE2b to a 64-bit integer. Hashing is independent of `PYTHONHASHSEED`, so results are reproducible across runs and machines.
2. **Exact containment pass.** An inverted index maps every shingle hash to the corpus docs containing it. For an eval doc, one pass over its shingles counts how many eval shingles each corpus doc covers. This finds verbatim and partial matches in time linear in the eval doc size plus its postings.
3. **Near-duplicate pass.** Every doc gets a MinHash signature: 128 universal hash functions `(a*x + b) mod (2^61 - 1)` applied to its shingle hashes, taking the minimum. Signatures are split into 32 bands of 4 rows; corpus docs sharing any band key with an eval doc become candidates. Candidates are then **verified with exact Jaccard** on the stored shingle sets, so LSH never creates a false `near` match.
4. **Classification and evidence.** Verbatim beats near beats partial; preference order for near matches is Jaccard, then containment, then corpus order. The evidence `k`-gram is the first eval n-gram whose hash appears in the matched corpus doc. The JSON evidence string is the full joined n-gram; the text report truncates long evidence for display.
5. **Determinism.** MinHash coefficients come from `random.Random(20261216)`. The same inputs and options produce byte-identical JSON. The test suite checks the whole pipeline against an independent brute-force all-pairs reference on a fixed random corpus.

Why zero dependencies? The whole tool is one readable file that runs anywhere Python runs: CI runners, locked-down lab machines, reviewer laptops. For a first-pass contamination audit, `python shinglewatch.py` should be the only setup step.

## Limits

- **It is a signal, not proof of training on the eval set.** Overlap can come from shared licenses, public-domain text, standard boilerplate, common phrasing, or a shared source that both the eval and corpus legitimately used. Read the evidence before drawing conclusions.
- **Paraphrases, translations, and reordered text are not detected.** Word k-shingles catch copied phrasing, not semantic leakage. A model trained on a rewritten version of the eval set will look clean here.
- **MinHash/LSH is probabilistic.** Exact full containment is found for every eval doc via the inverted index, regardless of LSH. Non-verbatim `near` matches rely on LSH candidate generation, so some pairs above the Jaccard threshold can be missed. Raise `--bands` (with `--hashes` divisible by it) for higher recall; lower `--threshold` to surface weaker matches.
- **A document stitched evenly across several corpus docs can be `clean`.** Statuses consider one corpus doc at a time. `global_containment` in the JSON reports coverage across the whole corpus so you can still catch that pattern. For example, half of a 60-token doc from corpus A plus half from corpus B yields per-doc containment of 0.44 (clean) but `global_containment` of 0.88.
- **Word shingles only.** Punctuation and capitalization are discarded; code, tables, and math can be under- or over-matched depending on tokenization. Short n-grams (small `k`) produce more boilerplate hits.
- **In-memory pure Python.** All corpus shingle sets, signatures, and band buckets live in RAM. On the development machine, 100 corpus docs + 20 eval docs at 200 tokens each run in about 0.65 s. This is built for benchmark slices, not web-scale deduplication of trillions of tokens; use a distributed MinHash system for that.
- **English-agnostic but not language-aware.** Unicode word tokenization works for many languages, but no stemming or stop-word handling is applied, and the report text is English.
- **The bundled examples are synthetic.** Summary numbers in the README come from those invented documents, not from a real benchmark.

## Development

No dependencies, no build step required. Run the tests with the standard library:

```bash
python -m unittest discover -s tests -v
python shinglewatch.py examples/eval.jsonl --corpus examples/corpus.jsonl
```

The suite has 23 unittest tests: tokenization and shingling, MinHash estimation, parameter validation, status classification (verbatim, sub-document containment, near, partial, clean, stitched-doc behavior), threshold effects, short-document handling, Unicode, deterministic JSON and key order, text rendering, JSONL/plain-text loaders and errors, CLI end-to-end flows with exit codes, custom fields and multiple corpora, narrow-encoding (cp1252) output with non-ASCII evidence, and a brute-force consistency check on a fixed random corpus. CI runs them on Ubuntu and Windows with Python 3.9 and 3.12.

```text
shinglewatch.py              single-file implementation + CLI
tests/test_shinglewatch.py   unittest suite (23 tests)
examples/eval.jsonl          synthetic eval docs
examples/corpus.jsonl        synthetic corpus docs
assets/demo.svg              terminal demo in the README
.github/workflows/test.yml   CI: tests + CLI demo
pyproject.toml               optional pip install (console script)
```

## License

MIT. See [LICENSE](LICENSE).
