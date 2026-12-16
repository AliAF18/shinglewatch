#!/usr/bin/env python3
"""ShingleWatch: find exact and near-duplicate overlap between eval sets and corpora.

Zero dependencies. Python 3.9+.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

__version__ = "0.1.0"
TOOL = "shinglewatch"

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
TEXT_FIELDS: Tuple[str, ...] = ("text", "content", "prompt", "question", "document", "body", "completion")
ID_FIELDS: Tuple[str, ...] = ("id", "task_id", "instance_id", "doc_id", "name")

PRIME = (1 << 61) - 1
MINHASH_SEED = 20261216

STATUS_ORDER = {"verbatim": 0, "near": 1, "partial": 2, "clean": 3}
MAX_TEXT_MATCHES = 50
MAX_CLEAN_IDS = 12


class ShingleWatchError(Exception):
    """Base class for expected input and configuration errors."""


class DataError(ShingleWatchError):
    """A file could not be read or did not match the input contract."""


class ConfigError(ShingleWatchError):
    """A CLI option or API parameter is out of range."""


@dataclass(frozen=True)
class Doc:
    """A loaded document before shingling."""

    id: str
    source: str
    tokens: Tuple[str, ...]


@dataclass(frozen=True)
class PreparedDoc:
    """A document with its k-shingle set."""

    id: str
    source: str
    tokens: Tuple[str, ...]
    shingles: FrozenSet[int]


def tokenize(text: str) -> List[str]:
    """Lowercase and split into Unicode alphanumeric word tokens."""
    return TOKEN_RE.findall(text.lower())


def hash_shingle(tokens: Sequence[str]) -> int:
    """Deterministic 64-bit hash of an n-gram (independent of PYTHONHASHSEED)."""
    payload = "\x1f".join(tokens).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def build_shingles(tokens: Sequence[str], k: int) -> FrozenSet[int]:
    """Return the set of hashed word k-shingles of a token sequence."""
    if k < 1:
        raise ConfigError("--k must be at least 1")
    if len(tokens) < k:
        return frozenset()
    return frozenset(hash_shingle(tokens[i : i + k]) for i in range(len(tokens) - k + 1))


def jaccard(left: FrozenSet[int], right: FrozenSet[int]) -> float:
    """Exact Jaccard similarity of two shingle sets."""
    if not left and not right:
        return 0.0
    union = len(left) + len(right) - len(left & right)
    return len(left & right) / union if union else 0.0


def _hash_coefficients(num_hashes: int, seed: int = MINHASH_SEED) -> List[Tuple[int, int]]:
    rng = random.Random(seed)
    return [(rng.randrange(1, PRIME), rng.randrange(0, PRIME)) for _ in range(num_hashes)]


def minhash_signature(
    shingles: Iterable[int], num_hashes: int, seed: int = MINHASH_SEED
) -> Tuple[int, ...]:
    """MinHash signature using deterministic universal hashing over a Mersenne prime."""
    values = [value % PRIME for value in shingles]
    if not values:
        raise ValueError("cannot sign an empty shingle set")
    if num_hashes < 1:
        raise ConfigError("--hashes must be at least 1")
    signature: List[int] = []
    for a, b in _hash_coefficients(num_hashes, seed):
        best = PRIME
        for value in values:
            hashed = (a * value + b) % PRIME
            if hashed < best:
                best = hashed
        signature.append(best)
    return tuple(signature)


def minhash_estimate(left: Sequence[int], right: Sequence[int]) -> float:
    """Fraction of equal positions in two MinHash signatures (Jaccard estimate)."""
    if len(left) != len(right):
        raise ValueError("signatures must have the same length")
    if not left:
        return 0.0
    return sum(1 for a, b in zip(left, right) if a == b) / len(left)


def validate_params(k: int, hashes: int, bands: int, threshold: float, flag_containment: float) -> None:
    if k < 1:
        raise ConfigError("--k must be at least 1")
    if hashes < 1:
        raise ConfigError("--hashes must be at least 1")
    if bands < 1:
        raise ConfigError("--bands must be at least 1")
    if hashes % bands != 0:
        raise ConfigError("--hashes must be divisible by --bands (rows per band = hashes / bands)")
    if not 0.0 <= threshold <= 1.0:
        raise ConfigError("--threshold must be between 0 and 1")
    if not 0.0 <= flag_containment <= 1.0:
        raise ConfigError("--flag-containment must be between 0 and 1")


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


def _pick_text(record: Dict[str, Any], explicit: Optional[str], where: str) -> str:
    if explicit is not None:
        if explicit not in record:
            raise DataError(f"{where}: missing text field {explicit!r}")
        value = record[explicit]
        if not isinstance(value, str):
            raise DataError(f"{where}: text field {explicit!r} must be a string")
        return value

    for key in TEXT_FIELDS:
        if key in record and isinstance(record[key], str):
            return record[key]

    raise DataError(
        f"{where}: no text field found (looked for {', '.join(TEXT_FIELDS)}); pass --text-field or --corpus-text-field"
    )


def _pick_id(record: Dict[str, Any], explicit: Optional[str], fallback: str, where: str) -> str:
    def normalize(value: Any) -> Optional[str]:
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        return None

    if explicit is not None:
        value = record.get(explicit)
        normalized = normalize(value)
        if normalized is None:
            raise DataError(f"{where}: missing or non-scalar id field {explicit!r}")
        return normalized

    for key in ID_FIELDS:
        if key in record:
            normalized = normalize(record[key])
            if normalized is not None:
                return normalized

    return fallback


def make_doc(doc_id: str, source: str, text: str) -> Doc:
    """Tokenize raw text into a Doc."""
    return Doc(id=doc_id, source=source, tokens=tuple(tokenize(text)))


def load_documents(
    path: str,
    *,
    role: str,
    text_field: Optional[str] = None,
    id_field: Optional[str] = None,
) -> List[Doc]:
    """Load JSONL (one object per line) or plain text (one document per line) files."""
    file_path = Path(path)

    try:
        raw = file_path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise DataError(f"{path}: file not found")
    except IsADirectoryError:
        raise DataError(f"{path}: is a directory, expected a file")
    except OSError as exc:
        raise DataError(f"{path}: {exc}")
    except UnicodeDecodeError:
        raise DataError(f"{path}: not valid UTF-8 text")

    numbered = [(number, line) for number, line in enumerate(raw.splitlines(), start=1) if line.strip()]
    if not numbered:
        return []

    first = numbered[0][1].lstrip()
    looks_jsonl = file_path.suffix.lower() == ".jsonl" or first.startswith("{")
    prefix = "eval" if role == "eval" else file_path.stem
    docs: List[Doc] = []

    if looks_jsonl:
        for line_number, line in numbered:
            where = f"{path}:{line_number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"{where}: invalid JSON ({exc.msg})")
            if not isinstance(record, dict):
                raise DataError(f"{where}: expected a JSON object")
            content = _pick_text(record, text_field, where)
            fallback = f"{prefix}-{len(docs) + 1:04d}"
            doc_id = _pick_id(record, id_field, fallback, where)
            docs.append(make_doc(doc_id, str(path), content))
    else:
        if text_field is not None or id_field is not None:
            raise DataError(f"{path}: text-field and id-field options only apply to JSONL input")
        for line_number, line in numbered:
            content = line.strip()
            if not content:
                continue
            docs.append(make_doc(f"{prefix}-{len(docs) + 1:04d}", str(path), content))

    return docs


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _prepare(docs: Sequence[Doc], k: int) -> Tuple[List[PreparedDoc], int]:
    prepared: List[PreparedDoc] = []
    skipped = 0
    for doc in docs:
        if len(doc.tokens) < k:
            skipped += 1
            continue
        shingles = build_shingles(doc.tokens, k)
        prepared.append(PreparedDoc(id=doc.id, source=doc.source, tokens=doc.tokens, shingles=shingles))
    return prepared, skipped


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _first_matching_ngram(tokens: Sequence[str], k: int, other_shingles: FrozenSet[int]) -> Optional[str]:
    for start in range(0, len(tokens) - k + 1):
        gram = tokens[start : start + k]
        if hash_shingle(gram) in other_shingles:
            return " ".join(gram)
    return None


def analyze(
    eval_docs: Sequence[Doc],
    corpus_docs: Sequence[Doc],
    *,
    k: int = 8,
    hashes: int = 128,
    bands: int = 32,
    threshold: float = 0.5,
    flag_containment: float = 0.5,
    seed: int = MINHASH_SEED,
) -> Dict[str, Any]:
    """Compare every eval document against the corpus and return a JSON-ready report."""
    validate_params(k, hashes, bands, threshold, flag_containment)
    if not eval_docs:
        raise DataError("eval set has no documents")
    if not corpus_docs:
        raise DataError("corpus has no documents")

    eval_prepared, skipped_eval = _prepare(eval_docs, k)
    corpus_prepared, skipped_corpus = _prepare(corpus_docs, k)

    if not eval_prepared:
        raise DataError(f"eval set has no documents with at least {k} tokens; lower --k")
    if not corpus_prepared:
        raise DataError(f"corpus has no documents with at least {k} tokens; lower --k")

    rows = hashes // bands

    # Inverted index for exact containment.
    postings: Dict[int, List[int]] = {}
    for corpus_index, doc in enumerate(corpus_prepared):
        for shingle in doc.shingles:
            postings.setdefault(shingle, []).append(corpus_index)

    # MinHash + LSH band buckets for candidate generation.
    band_buckets: List[Dict[Tuple[int, ...], List[int]]] = [{} for _ in range(bands)]
    for corpus_index, doc in enumerate(corpus_prepared):
        signature = minhash_signature(doc.shingles, hashes, seed)
        for band in range(bands):
            key = signature[band * rows : (band + 1) * rows]
            band_buckets[band].setdefault(key, []).append(corpus_index)

    matches: List[Dict[str, Any]] = []
    counts_by_status = {"verbatim": 0, "near": 0, "partial": 0, "clean": 0}

    for doc in eval_prepared:
        eval_shingles = doc.shingles
        eval_count = len(eval_shingles)

        # Exact containment pass: count how many eval shingles each corpus doc covers.
        counts: Dict[int, int] = {}
        for shingle in eval_shingles:
            for corpus_index in postings.get(shingle, ()):
                counts[corpus_index] = counts.get(corpus_index, 0) + 1

        global_found = sum(1 for shingle in eval_shingles if shingle in postings)
        global_containment = global_found / eval_count
        exact_best = max(counts.items(), key=lambda item: (item[1], -item[0]))[0] if counts else None

        # Near-duplicate pass: LSH candidates, verified with exact Jaccard.
        signature = minhash_signature(eval_shingles, hashes, seed)
        candidate_indices = set()
        for band in range(bands):
            key = signature[band * rows : (band + 1) * rows]
            for corpus_index in band_buckets[band].get(key, ()):
                candidate_indices.add(corpus_index)
        if exact_best is not None:
            candidate_indices.add(exact_best)

        near_best: Optional[int] = None
        near_key: Optional[Tuple[float, float, int]] = None
        for corpus_index in sorted(candidate_indices):
            intersection = len(eval_shingles & corpus_prepared[corpus_index].shingles)
            if intersection == 0:
                continue
            containment = intersection / eval_count
            jaccard_value = intersection / (
                eval_count + len(corpus_prepared[corpus_index].shingles) - intersection
            )
            if jaccard_value >= threshold:
                key = (jaccard_value, containment, -corpus_index)
                if near_key is None or key > near_key:
                    near_key = key
                    near_best = corpus_index

        chosen_index: Optional[int] = None
        chosen_status = "clean"
        chosen_containment = 0.0
        chosen_jaccard = 0.0

        if exact_best is not None:
            intersection = counts[exact_best]
            containment = intersection / eval_count
            jaccard_value = intersection / (
                eval_count + len(corpus_prepared[exact_best].shingles) - intersection
            )
            if intersection == eval_count:
                # Every shingle of the eval doc sits in one corpus doc: verbatim containment.
                chosen_index = exact_best
                chosen_status = "verbatim"
                chosen_containment = containment
                chosen_jaccard = jaccard_value

        if chosen_index is None and near_best is not None:
            intersection = len(eval_shingles & corpus_prepared[near_best].shingles)
            chosen_index = near_best
            chosen_status = "near"
            chosen_containment = intersection / eval_count
            chosen_jaccard = intersection / (
                eval_count + len(corpus_prepared[near_best].shingles) - intersection
            )

        if chosen_index is None and exact_best is not None:
            intersection = counts[exact_best]
            chosen_index = exact_best
            chosen_containment = intersection / eval_count
            chosen_jaccard = intersection / (
                eval_count + len(corpus_prepared[exact_best].shingles) - intersection
            )
            chosen_status = "partial" if chosen_containment >= flag_containment else "clean"

        corpus_doc = corpus_prepared[chosen_index] if chosen_index is not None else None
        evidence = (
            _first_matching_ngram(doc.tokens, k, corpus_doc.shingles)
            if corpus_doc is not None and chosen_status != "clean"
            else None
        )
        flagged = chosen_status != "clean"
        counts_by_status[chosen_status] += 1

        matches.append(
            {
                "eval_id": doc.id,
                "eval_source": doc.source,
                "status": chosen_status,
                "flagged": flagged,
                "containment": round(chosen_containment, 4),
                "jaccard": round(chosen_jaccard, 4),
                "global_containment": round(global_containment, 4),
                "corpus_id": corpus_doc.id if corpus_doc is not None else None,
                "corpus_source": corpus_doc.source if corpus_doc is not None else None,
                "matched_ngram": evidence,
                "eval_tokens": len(doc.tokens),
                "corpus_tokens": len(corpus_doc.tokens) if corpus_doc is not None else None,
                "eval_shingles": eval_count,
                "corpus_shingles": len(corpus_doc.shingles) if corpus_doc is not None else None,
            }
        )

    evaluated = len(matches)
    flagged_count = counts_by_status["verbatim"] + counts_by_status["near"] + counts_by_status["partial"]

    return {
        "tool": TOOL,
        "version": __version__,
        "params": {
            "k": k,
            "hashes": hashes,
            "bands": bands,
            "rows": rows,
            "jaccard_threshold": threshold,
            "containment_threshold": flag_containment,
            "minhash_seed": seed,
        },
        "eval_docs": len(eval_docs),
        "corpus_docs": len(corpus_docs),
        "skipped_short_eval": skipped_eval,
        "skipped_short_corpus": skipped_corpus,
        "summary": {
            "evaluated": evaluated,
            "flagged": flagged_count,
            "verbatim": counts_by_status["verbatim"],
            "near": counts_by_status["near"],
            "partial": counts_by_status["partial"],
            "clean": counts_by_status["clean"],
            "flagged_share": round(_ratio(flagged_count, evaluated), 4),
        },
        "matches": matches,
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def format_bar(fraction: float) -> str:
    filled = max(0, min(10, int(round(fraction * 10))))
    return "[" + "#" * filled + "-" * (10 - filled) + "]"


def _shorten(value: str, limit: int = 140) -> str:
    return value if len(value) <= limit else value[: limit - 3] + "..."


def format_report(result: Dict[str, Any]) -> str:
    """Render the plain-ASCII terminal report."""
    params = result["params"]
    summary = result["summary"]
    k = params["k"]
    evaluated = summary["evaluated"]
    share = summary["flagged_share"]

    lines: List[str] = []
    eval_label = f"eval {result['eval_docs']} docs"
    if result["skipped_short_eval"]:
        eval_label += f" ({result['skipped_short_eval']} skipped: fewer than {k} tokens)"
    corpus_label = f"corpus {result['corpus_docs']} docs"
    if result["skipped_short_corpus"]:
        corpus_label += f" ({result['skipped_short_corpus']} skipped)"

    lines.append(f"SHINGLEWATCH  {eval_label} | {corpus_label} | k={k} word shingles")
    lines.append(
        f"MinHash/LSH: {params['hashes']} hashes, {params['bands']} bands x {params['rows']} rows"
        f" | thresholds: Jaccard >= {params['jaccard_threshold']:.2f},"
        f" containment >= {params['containment_threshold']:.2f}"
    )
    lines.append("")
    lines.append(
        f"CONTAMINATED  {summary['flagged']} of {evaluated} eval docs flagged"
        f"  ({summary['verbatim']} verbatim, {summary['near']} near, {summary['partial']} partial)"
        f"  {format_bar(share)}  {share * 100:.1f}%"
    )

    flagged_matches = [match for match in result["matches"] if match["flagged"]]
    flagged_matches.sort(
        key=lambda match: (
            STATUS_ORDER[match["status"]],
            -match["jaccard"],
            -match["containment"],
            match["eval_id"],
        )
    )

    if flagged_matches:
        lines.append("")
        id_width = max(8, max(len(match["eval_id"]) for match in flagged_matches))

        for match in flagged_matches[:MAX_TEXT_MATCHES]:
            lines.append(
                f"  {match['status']:<9} {match['eval_id']:<{id_width}}"
                f"  containment {match['containment']:.3f}"
                f"  jaccard {match['jaccard']:.3f}"
                f"  <- {match['corpus_id']}"
            )
            if match["matched_ngram"]:
                lines.append(f"            evidence ({k}-gram): \"{_shorten(match['matched_ngram'])}\"")

        remaining = len(flagged_matches) - MAX_TEXT_MATCHES
        if remaining > 0:
            lines.append(f"  ... and {remaining} more flagged eval docs (use --json for all)")

    clean_ids = [match["eval_id"] for match in result["matches"] if not match["flagged"]]
    if clean_ids:
        lines.append("")
        if len(clean_ids) <= MAX_CLEAN_IDS:
            noun = "doc" if len(clean_ids) == 1 else "docs"
            lines.append(f"CLEAN  {len(clean_ids)} eval {noun}: {', '.join(clean_ids)}")
        else:
            lines.append(f"CLEAN  {len(clean_ids)} eval docs")

    lines.append("")
    lines.append(
        "Signal, not proof: exact n-gram overlap and MinHash/LSH near-duplicates are checked;"
    )
    lines.append("paraphrases, translations and reordered text are not detected.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise ConfigError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog=TOOL,
        description="Find exact and near-duplicate overlap between an eval set and corpora (benchmark contamination).",
        epilog=(
            "examples:\n"
            "  python shinglewatch.py eval.jsonl --corpus train.jsonl\n"
            "  python shinglewatch.py eval.jsonl --corpus train.jsonl --json > overlap.json\n"
            "  python shinglewatch.py eval.jsonl --corpus train.jsonl --fail-on-leak\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("eval", help="eval set file: JSONL objects or plain text (one document per line)")
    parser.add_argument(
        "--corpus",
        action="append",
        required=True,
        metavar="PATH",
        help="corpus/training file to search; repeat the option for multiple files",
    )
    parser.add_argument("--k", type=int, default=8, metavar="N", help="word shingle size (default: 8)")
    parser.add_argument(
        "--hashes", type=int, default=128, metavar="N", help="MinHash signature size (default: 128)"
    )
    parser.add_argument(
        "--bands",
        type=int,
        default=32,
        metavar="B",
        help="LSH bands; rows per band = hashes / bands (default: 32 -> 4 rows)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        metavar="X",
        help="minimum exact Jaccard similarity for a near-duplicate match (default: 0.5)",
    )
    parser.add_argument(
        "--flag-containment",
        type=float,
        default=0.5,
        metavar="C",
        help="flag an eval doc when this share of its shingles sits in one corpus doc (default: 0.5)",
    )
    parser.add_argument("--text-field", default=None, metavar="KEY", help="eval JSONL text field (default: auto-detect)")
    parser.add_argument("--id-field", default=None, metavar="KEY", help="eval JSONL id field (default: auto-detect)")
    parser.add_argument(
        "--corpus-text-field", default=None, metavar="KEY", help="corpus JSONL text field (default: auto-detect)"
    )
    parser.add_argument(
        "--corpus-id-field", default=None, metavar="KEY", help="corpus JSONL id field (default: auto-detect)"
    )
    parser.add_argument("--json", action="store_true", help="print the JSON report instead of text")
    parser.add_argument(
        "--fail-on-leak",
        action="store_true",
        help="exit with code 2 when at least one eval doc is flagged (for CI gates)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _print_safe(text: str, stream: Any = None) -> None:
    """Print without crashing when stdout/stderr use a narrow encoding (for example cp1252)."""
    target = stream if stream is not None else sys.stdout
    try:
        print(text, file=target)
    except UnicodeEncodeError:
        encoding = getattr(target, "encoding", None) or "utf-8"
        safe = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        print(safe, file=target)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except ConfigError as exc:
        _print_safe(f"{TOOL}: error: {exc}\nTry '{TOOL} --help'.", sys.stderr)
        return 1

    try:
        validate_params(args.k, args.hashes, args.bands, args.threshold, args.flag_containment)
        eval_docs = load_documents(args.eval, role="eval", text_field=args.text_field, id_field=args.id_field)
        if not eval_docs:
            raise DataError(f"{args.eval}: no documents found")
        corpus_docs: List[Doc] = []
        for corpus_path in args.corpus:
            docs = load_documents(
                corpus_path,
                role="corpus",
                text_field=args.corpus_text_field,
                id_field=args.corpus_id_field,
            )
            if not docs:
                raise DataError(f"{corpus_path}: no documents found")
            corpus_docs.extend(docs)
        result = analyze(
            eval_docs,
            corpus_docs,
            k=args.k,
            hashes=args.hashes,
            bands=args.bands,
            threshold=args.threshold,
            flag_containment=args.flag_containment,
        )
    except ShingleWatchError as exc:
        _print_safe(f"{TOOL}: error: {exc}", sys.stderr)
        return 1

    if args.json:
        _print_safe(json.dumps(result, indent=2))
    else:
        _print_safe(format_report(result))

    if args.fail_on_leak and result["summary"]["flagged"] > 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
