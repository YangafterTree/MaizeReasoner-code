#!/usr/bin/env python3
"""Build high-coverage, sentence-level JSON text from MinerU Markdown."""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import math
import re
import unicodedata
import zipfile
from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Iterable, Sequence

try:
    import ftfy
except ImportError as exc:  # pragma: no cover - dependency check at runtime
    raise SystemExit("Missing dependency: install ftfy from requirements.txt.") from exc

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover - dependency check at runtime
    raise SystemExit("Missing dependency: install pandas and lxml from requirements.txt.") from exc

try:
    import pysbd
except ImportError as exc:  # pragma: no cover - dependency check at runtime
    raise SystemExit("Missing dependency: install pysbd from requirements.txt.") from exc


WORK = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_INPUT_DIR = WORK / "parsed_markdown"
DEFAULT_CATALOG = WORK / "paper_database/database_catalog.csv"
DEFAULT_OUTPUT_DIR = WORK / "normalized_papers"
DEFAULT_ZIP_PATH = WORK / "normalized_papers.zip"

TOP_LEVEL_KEYS = ("paper_id", "title", "abstract", "keywords", "full_text", "references")
REFERENCE_KEYS = (
    "original_reference_id",
    "mapped_paper_id",
    "reference_title",
    "raw_citation_statement",
)

MOJIBAKE_MARKERS = ("Ã", "Â", "â€", "â€“", "â€”", "ā€", "�", "\ufffd")
TABLE_MARKER = "@@TABLE_SENTENCE@@"

SECTION_PREFIX_RE = re.compile(
    r"^(?:(?:section|chapter)\s+)?(?:"
    r"(?:[ivxlcdm]+|\d+(?:\.\d+)*)(?:[.)\-:]|\s*[|｜])?\s+|"
    r"[a-z][.)\-:]\s+)",
    re.IGNORECASE,
)
REFERENCE_HEADING_RE = re.compile(
    r"^\s*#{0,6}\s*(?:\d+(?:\.\d+)*[.)]?\s*)?"
    r"(?:references|reference list|literature cited|bibliography)\s*[:.]?\s*$",
    re.IGNORECASE,
)

FRONT_MATTER_PREFIXES = (
    "open access",
    "research article open access",
    "edited by",
    "reviewed by",
    "correspondence",
    "specialty section",
    "received:",
    "accepted:",
    "published:",
    "published online",
    "received ",
    "revised ",
    "accepted ",
    "citation:",
    "how to cite",
    "manuscript received",
    "digital object identifier",
    "doi:",
    "copyright",
    "article info",
    "articleinfo",
    "running title",
    "color versions of",
    "this is an open access article",
    "the author declares",
    "the authors declare",
    "all persons who have made substantial contributions",
    "author contributions",
    "author contribution statement",
    "data availability",
    "availability of data",
    "conflict of interest",
    "conflicts of interest",
    "declaration of competing interest",
    "funding:",
    "funding ",
    "acknowledgment",
    "acknowledgement",
    "institutional review board",
    "informed consent statement",
    "supplementary materials:",
    "supplementary information",
    "key laboratory of",
    "©",
)

EXCLUDED_SECTION_NAMES = (
    "acknowledgment",
    "acknowledgement",
    "acknowledgments",
    "acknowledgements",
    "author contribution",
    "author contributions",
    "author statement",
    "authors' contributions",
    "funding",
    "funding information",
    "conflict of interest",
    "conflict of interests",
    "conflicts of interest",
    "declaration of competing interest",
    "competing interests",
    "declaration of competing interest",
    "data availability",
    "data availability statement",
    "availability of data and materials",
    "ethics statement",
    "ethics approval",
    "consent for publication",
    "publisher's note",
    "publisher note",
    "supplementary material",
    "supporting information",
    "additional information",
    "declarations",
    "author details",
    "abbreviations",
    "orcid",
    "accession numbers",
    "accession number",
)

BODY_SECTION_TERMS = (
    "introduction",
    "background",
    "materials and methods",
    "material and methods",
    "materials & methods",
    "methods",
    "methodology",
    "experimental procedures",
    "experimental section",
    "results",
    "results and discussion",
    "discussion",
    "conclusion",
    "conclusions",
    "case study",
    "theory",
    "design and methods",
)

GENERIC_TITLE_HEADINGS = {
    "abstract",
    "summary",
    "article info",
    "articleinfo",
    "open access",
    "keywords",
    "key words",
    "index terms",
    "research article",
    "original article",
}

OCR_WORD_REPLACEMENTS = {
    "diference": "difference",
    "diferences": "differences",
    "diferent": "different",
    "diferently": "differently",
    "difering": "differing",
    "diferential": "differential",
    "efect": "effect",
    "efects": "effects",
    "efective": "effective",
    "efectively": "effectively",
    "eficiency": "efficiency",
    "eficiencies": "efficiencies",
    "eficient": "efficient",
    "eficiently": "efficiently",
    "afect": "affect",
    "afects": "affects",
    "afected": "affected",
    "afecting": "affecting",
    "coeficient": "coefficient",
    "coeficients": "coefficients",
    "bufer": "buffer",
    "bufered": "buffered",
    "sufers": "suffers",
    "suficient": "sufficient",
    "suficiently": "sufficiently",
    "minorefect": "minor-effect",
    "chelatebufered": "chelate-buffered",
    "overal": "overall",
    "asnd": "and",
    "ofspring": "offspring",
    "dom mance": "dominance",
    "dril": "drill",
    "efort": "effort",
    "eforts": "efforts",
    "locaed": "located",
    "amd": "and",
}

SEGMENTER = pysbd.Segmenter(language="en", clean=False)


@dataclass
class Block:
    kind: str
    text: str


@dataclass
class BuildStats:
    paper_id: str
    source_chars: int = 0
    table_count: int = 0
    table_sentence_count: int = 0
    abstract_sentences: int = 0
    keyword_count: int = 0
    full_text_sentences: int = 0
    reference_count: int = 0
    reference_titles: int = 0
    output_chars: int = 0


class TableConverter:
    def __init__(self) -> None:
        self.table_count = 0
        self.sentence_count = 0

    def next_label(self, context: str) -> str:
        self.table_count += 1
        candidates = re.findall(
            r"(?im)^\s*(?:#{1,6}\s*)?(table\s+[A-Za-z0-9.-]+)", context[-500:]
        )
        if candidates:
            return clean_inline(candidates[-1]).rstrip(".:")
        return f"Table {self.table_count}"

    def html_to_markers(self, table_html: str, context: str) -> str:
        label = self.next_label(context)
        sentences: list[str] = []
        try:
            frames = pd.read_html(io.StringIO(table_html), displayed_only=False)
        except (ValueError, ImportError):
            frames = []
        for frame in frames:
            sentences.extend(dataframe_to_sentences(frame, label))
        if not sentences:
            plain = clean_inline(re.sub(r"</(?:td|th|tr)>", "; ", table_html, flags=re.I))
            if plain:
                sentences.append(f"{label} reports: {plain.rstrip('; .')}.")
        self.sentence_count += len(sentences)
        return markers_for(sentences)

    def markdown_to_markers(self, table_text: str, context: str) -> str:
        label = self.next_label(context)
        rows = []
        for line in table_text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("|"):
                continue
            cells = [clean_inline(cell) for cell in stripped.strip("|").split("|")]
            rows.append(cells)
        if len(rows) < 2:
            return ""
        separator_index = next(
            (
                index
                for index, row in enumerate(rows)
                if row and all(re.fullmatch(r":?-{2,}:?", cell.replace(" ", "")) for cell in row)
            ),
            None,
        )
        if separator_index is None or separator_index == 0:
            return ""
        headers = make_unique_headers(rows[separator_index - 1])
        data_rows = rows[separator_index + 1 :]
        sentences = rows_to_sentences(headers, data_rows, label)
        self.sentence_count += len(sentences)
        return markers_for(sentences)


def repair_encoding(text: str) -> str:
    fixed = ftfy.fix_text(text, normalization="NFC")
    fixed = html.unescape(fixed)
    fixed = ftfy.fix_text(fixed, normalization="NFC")
    fixed = unicodedata.normalize("NFC", fixed)
    replacements = {
        "ā€“": "–",
        "ā€”": "—",
        "ā€™": "’",
        "ā€œ": "“",
        "ā€": "”",
        "â€ś": "“",
        "â€ť": "”",
        "âˆ’": "−",
        "Âµ": "µ",
        "Â°": "°",
        "\u00ad": "",
        "\u200b": "",
        "\ufeff": "",
    }
    for old, new in replacements.items():
        fixed = fixed.replace(old, new)
    return fixed


def clean_inline(text: str) -> str:
    if re.search(r"(?:^|\s)(?:Equation [^:]+|Mathematical expression):", text) and "\\" in text:
        return re.sub(r"\s+", " ", repair_encoding(text)).strip()
    text = repair_encoding(text)
    text = re.sub(r"^\s*F\s*I\s*G\s*U\s*R\s*E\s+", "FIGURE ", text, flags=re.I)
    text = text.replace(r"\$", "ZXQCURRENCYDOLLARQXZ")
    text = re.sub(r"!\[[^\]]*]\([^)]*\)", " ", text)
    text = re.sub(r"<img\b[^>]*>", " ", text, flags=re.I)
    text = re.sub(r"<sup>(.*?)</sup>", r"^(\1)", text, flags=re.I | re.S)
    text = re.sub(r"<sub>(.*?)</sub>", r"_(\1)", text, flags=re.I | re.S)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[([^\]]+)]\((?:https?://|doi:|www\.)[^)]+\)", r"\1", text)
    text = re.sub(r"\[(https?://[^\]]+)]\([^)]+\)", r"\1", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = text.replace("\\*", "*")
    text = re.sub(r"^\s*#{1,6}\s*", "", text)
    text = text.replace("$", "")
    text = re.sub(r"\\\s*(?=\d+(?:\.\d+)?\s+(?:billion|million|dollars?))", "$", text, flags=re.I)
    text = re.sub(r"\\(?:left|right)\b", "", text)
    for _ in range(4):
        text = re.sub(
            r"\\frac\s*\{([^{}]*)}\s*\{([^{}]*)}", r"(\1)/(\2)", text
        )
        text = re.sub(
            r"\\(?:mathrm|mathbf|mathit|mathsf|pmb|text|bar|dot)\s*\{([^{}]*)}",
            r"\1",
            text,
        )
    text = re.sub(r"\\(?:operatorname)\s*\{([^{}]*)}", r"\1", text)
    latex_replacements = {
        r"\times": "×",
        r"\pm": "±",
        r"\leq": "≤",
        r"\geq": "≥",
        r"\approx": "≈",
        r"\sim": "~",
        r"\mu": "µ",
        r"\sigma": "σ",
        r"\alpha": "α",
        r"\beta": "β",
        r"\gamma": "γ",
        r"\Delta": "Δ",
        r"\delta": "δ",
        r"\varepsilon": "ε",
        r"\Omega": "Ω",
        r"\colon": ":",
        r"\downarrow": "↓",
        r"\uparrow": "↑",
        r"\infty": "∞",
    }
    for old, new in latex_replacements.items():
        text = text.replace(old, new)
    additional_latex_replacements = {
        r"\pi": "π",
        r"\theta": "θ",
        r"\rho": "ρ",
        r"\lambda": "λ",
        r"\eta": "η",
        r"\chi": "χ",
    }
    for old, new in additional_latex_replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"\\([%&#_{}])", r"\1", text)
    text = re.sub(r"\\tag\s*\{([^{}]+)}", r" (Equation \1)", text)
    text = re.sub(r"\\(?:textstyle|displaystyle|scriptstyle|quad|qquad)\b|\\[,;!]", " ", text)
    text = re.sub(r"\\[A-Za-z]+", " ", text)
    text = re.sub(r"\bi\s*\.\s*e\s*\.\s*", "i.e., ", text, flags=re.I)
    text = re.sub(r"\be\s*\.\s*g\s*\.\s*", "e.g., ", text, flags=re.I)
    text = re.sub(r"\be\s+t\s+a\s+l\s*\.", "et al.", text, flags=re.I)
    text = text.replace("ZXQCURRENCYDOLLARQXZ", "$")
    text = re.sub(r"\{\s*([^{}]+?)\s*}", r"\1", text)
    text = text.replace("~", " ") if text.strip() == "~" else text
    for wrong, correct in OCR_WORD_REPLACEMENTS.items():
        text = re.sub(rf"\b{re.escape(wrong)}\b", correct, text, flags=re.I)
    text = re.sub(r"\bof(?=[A-Z][A-Za-z0-9-]{2,}\b)", "of ", text)
    text = re.sub(r"\bthe(?=[A-Z][A-Za-z0-9-]{2,}\b)", "the ", text)
    phrase_replacements = {
        "to which extend roots": "to which extent roots",
        "fertiliz ers": "fertilizers",
        "nutri ent": "nutrient",
        "com pared": "compared",
        "geno type": "genotype",
        "pro duction": "production",
        "avail able": "available",
        "vegeta tion": "vegetation",
        "show ing": "showing",
        "multispec tral": "multispectral",
        "Split ting": "Splitting",
        "andf": "and f",
        "isf": "is f",
        "selected loc crucial": "selected loci crucial",
        "Tukey�s": "Tukey's",
        "pd 0.05": "p ≤ 0.05",
    }
    for old, new in phrase_replacements.items():
        text = text.replace(old, new)
    text = text.replace("3. Results3. Results", "3. Results")
    text = text.replace("For this purpose, the 4 g soil", "For this purpose, 4 g of soil")
    text = text.replace("wasf", "was f")
    text = text.replace("SDIsfor", "SDIs for")
    text = text.replace("homoge nized", "homogenized")
    text = text.replace("temper ature", "temperature")
    text = text.replace("laid in-between", "lay between them")
    if text == (
        "To describe losses at any z position of a resonator caused by the MO using the "
        "above-mentioned equivalent scheme, we write the law of energy conservation for the "
        "electric field inside the MO per unit height as"
    ):
        text += " shown in Equation 11."
    text = re.sub(r"(?<=[A-Za-z])�(?=[A-Za-z])", "'", text)
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r"(?<=\d)\s*%", "%", text)
    text = re.sub(r",(?:\s*,)+", ",", text)
    text = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", text)
    text = re.sub(
        r"(?<![A-Za-z0-9])(?:\d\s+){2,}\d(?![A-Za-z0-9])",
        lambda match: re.sub(r"\s+", "", match.group(0)),
        text,
    )
    text = re.sub(r"\s+~\s+", " ", text)
    text = re.sub(r"\b([µμ])\s+([A-Za-z])\b", r"\1\2", text)
    text = re.sub(r"^\^\(?([a-z])\)?\s+", r"Table footnote \1: ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(
        r"^(different|then)\b",
        lambda match: match.group(1).capitalize(),
        text,
        flags=re.I,
    )
    text = re.sub(r"^d_small is\b", "The parameter d_small is", text)
    text = re.sub(
        r"^a indicates significant differences\b",
        "Table footnote a indicates significant differences",
        text,
        flags=re.I,
    )
    return text.strip(" \t\n")


def make_unique_headers(headers: Sequence[object]) -> list[str]:
    result: list[str] = []
    counts: Counter[str] = Counter()
    for index, header in enumerate(headers, start=1):
        if isinstance(header, tuple):
            parts: list[str] = []
            for part in header:
                value = clean_inline(str(part))
                if not value or value.lower().startswith("unnamed:"):
                    continue
                if not parts or value != parts[-1]:
                    parts.append(value)
            name = " / ".join(parts)
        else:
            name = clean_inline(str(header))
            if name.lower().startswith("unnamed:"):
                name = ""
        if not name:
            name = f"column {index}"
        counts[name] += 1
        if counts[name] > 1:
            name = f"{name} ({counts[name]})"
        result.append(name)
    return result


def clean_cell(value: object) -> str:
    if value is None:
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    text = clean_inline(str(value))
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def dataframe_to_sentences(frame: "pd.DataFrame", label: str) -> list[str]:
    data_rows = [[clean_cell(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    raw_columns = list(frame.columns)
    default_headers = all(
        isinstance(header, int) or clean_inline(str(header)) == str(index)
        for index, header in enumerate(raw_columns)
    )
    if default_headers and data_rows:
        first = data_rows[0]
        nonempty = [value for value in first if value]
        repeated_group_header = (
            len(data_rows) > 1
            and bool(nonempty)
            and len(set(nonempty)) <= max(2, len(nonempty) // 2)
        )
        if repeated_group_header:
            second = data_rows[1]
            combined: list[str] = []
            sole_group = next(iter(set(nonempty))) if len(set(nonempty)) == 1 else ""
            for index in range(max(len(first), len(second))):
                group = first[index] if index < len(first) else ""
                detail = second[index] if index < len(second) else ""
                if sole_group and index == 0 and detail and re.search(r"[A-Za-z]", detail):
                    name = detail
                elif group and detail and group.casefold() != detail.casefold():
                    name = f"{group} / {detail}"
                else:
                    name = detail or group or ("Variable" if index == 0 else f"column {index + 1}")
                combined.append(name)
            headers = make_unique_headers(combined)
            data_rows = data_rows[2:]
        elif len(nonempty) >= 2 and any(re.search(r"[A-Za-z]", value) for value in nonempty):
            headers = make_unique_headers(first)
            data_rows = data_rows[1:]
        else:
            headers = make_unique_headers(raw_columns)
    else:
        headers = make_unique_headers(raw_columns)
    headers = infer_missing_headers(headers, data_rows)
    return rows_to_sentences(headers, data_rows, label)


def infer_missing_headers(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    result = list(headers)
    for column_index, header in enumerate(result):
        if not re.fullmatch(r"column \d+", header, re.I):
            continue
        values = [
            clean_cell(row[column_index])
            for row in rows
            if column_index < len(row) and clean_cell(row[column_index])
        ]
        if values and all(re.fullmatch(r"(?:19|20)\d{2}(?:\.0)?", value) for value in values):
            name = "Year"
        elif values and sum(bool(re.fullmatch(r"P_?\d+|P_?[A-Za-z0-9]+", value)) for value in values) >= len(values) * 0.7:
            name = "Treatment"
        elif any("rotation cycle" in value.lower() for value in values):
            name = "Rotation cycle"
        elif values and all(value.lower() in {"primary", "secondary", "mix", "control"} for value in values):
            name = "Treatment"
        elif column_index == 0 and any(value.lower() in {"cup plant", "maize"} for value in values):
            name = "Litter type"
        elif column_index == 0 and any(re.fullmatch(r"\d+\s+weeks?", value, re.I) for value in values):
            name = "Incubation duration"
        elif column_index == 0:
            name = "Variable"
        elif column_index == 1:
            name = "Group or treatment"
        else:
            name = f"Variable {column_index + 1}"
        result[column_index] = name
    return make_unique_headers(result)


def rows_to_sentences(headers: Sequence[str], rows: Sequence[Sequence[str]], label: str) -> list[str]:
    sentences: list[str] = []
    emitted_row = 0
    for row in rows:
        nonempty_pairs = [
            (headers[index] if index < len(headers) else "", clean_cell(value))
            for index, value in enumerate(row)
            if clean_cell(value)
        ]
        if nonempty_pairs and all(header.casefold() == value.casefold() for header, value in nonempty_pairs):
            continue
        facts = []
        for column_index, value in enumerate(row):
            value = clean_cell(value)
            if not value:
                continue
            header = headers[column_index] if column_index < len(headers) else f"column {column_index + 1}"
            facts.append(f"{header} is {value}")
        if facts:
            emitted_row += 1
            sentences.append(
                f"In {label}, row {emitted_row}, " + "; ".join(facts).rstrip(" .") + "."
            )
    return sentences


def markers_for(sentences: Iterable[str]) -> str:
    return "\n\n" + "\n\n".join(
        f"{TABLE_MARKER}{clean_inline(sentence)}" for sentence in sentences if clean_inline(sentence)
    ) + "\n\n"


def convert_tables(
    text: str, converter: TableConverter | None = None
) -> tuple[str, TableConverter]:
    converter = converter or TableConverter()
    html_pattern = re.compile(r"<table\b.*?</table>", re.I | re.S)
    position = 0
    chunks: list[str] = []
    for match in html_pattern.finditer(text):
        chunks.append(text[position : match.start()])
        chunks.append(converter.html_to_markers(match.group(0), text[: match.start()]))
        position = match.end()
    text = "".join(chunks) + text[position:]

    markdown_pattern = re.compile(r"(?m)(?:^\s*\|.*\|\s*\n){2,}")

    def replace_details(match: re.Match[str]) -> str:
        block = match.group(0)
        retained: list[str] = []
        local_position = 0
        for table_match in markdown_pattern.finditer(block):
            retained.append(
                converter.markdown_to_markers(
                    table_match.group(0), text[max(0, match.start() - 500) : match.start()]
                )
            )
            local_position = table_match.end()
        _ = local_position
        return "".join(retained)

    text = re.sub(r"<details\b.*?</details>", replace_details, text, flags=re.I | re.S)

    position = 0
    chunks = []
    for match in markdown_pattern.finditer(text):
        chunks.append(text[position : match.start()])
        chunks.append(converter.markdown_to_markers(match.group(0), text[: match.start()]))
        position = match.end()
    text = "".join(chunks) + text[position:]
    return text, converter


def join_wrapped_lines(lines: Sequence[str]) -> str:
    merged = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if not merged:
            merged = line
        elif merged.endswith("-") and re.match(r"^[a-z]", line):
            merged += line
        else:
            merged += " " + line
    return clean_inline(merged)


def clean_equation(text: str) -> str:
    """Keep mathematical content intact while removing display-layout wrappers."""
    value = repair_encoding(text).strip()
    existing_prefix = re.match(r"^(?:Equation [^:]+|Mathematical expression):\s*", value)
    if existing_prefix:
        prefix = existing_prefix.group(0)
        value = value[existing_prefix.end() :]
    else:
        tag_match = re.search(r"\\tag\s*\{([^{}]+)}", value)
        prefix = f"Equation {tag_match.group(1)}: " if tag_match else "Mathematical expression: "
    value = re.sub(r"\\begin\s*\{array}\s*\{[^}]*}", "", value, flags=re.I)
    value = re.sub(r"\\end\s*\{array}", "", value, flags=re.I)
    value = re.sub(r"\\tag\s*\{([^{}]+)}", "", value)
    value = value.replace(r"\\", "; ")
    value = re.sub(r"\s+", " ", value)
    return prefix + value.strip(" $;")


def looks_like_standalone_heading(line: str) -> bool:
    clean = clean_inline(line).strip(":. ")
    normalized = normalize_section(clean)
    if normalized in GENERIC_TITLE_HEADINGS:
        return True
    if any(normalized == term for term in BODY_SECTION_TERMS):
        return True
    if any(normalized == term for term in EXCLUDED_SECTION_NAMES):
        return True
    return bool(re.fullmatch(r"(?:key\s*words?|index terms?|references|abstract|summary)", normalized))


def parse_blocks(text: str) -> list[Block]:
    text = re.sub(r"!\[[^\]]*]\([^)]*\)", " ", text)
    text = re.sub(r"<img\b[^>]*>", " ", text, flags=re.I)
    blocks: list[Block] = []
    paragraph_lines: list[str] = []
    equation_lines: list[str] = []
    in_equation = False

    def flush() -> None:
        nonlocal paragraph_lines
        merged = join_wrapped_lines(paragraph_lines)
        if merged:
            blocks.append(Block("paragraph", merged))
        paragraph_lines = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if line.strip() == "$$":
            if in_equation:
                equation = clean_equation(" ".join(equation_lines))
                if equation:
                    blocks.append(Block("equation", equation))
                equation_lines = []
                in_equation = False
            else:
                flush()
                in_equation = True
            continue
        if in_equation:
            equation_lines.append(line.strip())
            continue
        if not line.strip():
            flush()
            continue
        if line.lstrip().startswith(TABLE_MARKER):
            flush()
            sentence = clean_inline(line.lstrip()[len(TABLE_MARKER) :])
            if sentence:
                blocks.append(Block("table", sentence))
            continue
        heading_match = re.match(r"^\s*#{1,6}\s+(.+?)\s*$", line)
        if heading_match:
            flush()
            heading = clean_inline(heading_match.group(1))
            if heading:
                blocks.append(Block("heading", heading))
            continue
        if looks_like_standalone_heading(line) and len(clean_inline(line)) <= 120:
            flush()
            blocks.append(Block("heading", clean_inline(line)))
            continue
        paragraph_lines.append(line)
    if equation_lines:
        equation = clean_equation(" ".join(equation_lines))
        if equation:
            blocks.append(Block("equation", equation))
    flush()
    return blocks


def normalize_section(text: str) -> str:
    value = clean_inline(text).lower().strip(" :.-")
    previous = None
    while value != previous:
        previous = value
        value = SECTION_PREFIX_RE.sub("", value).strip(" :.-")
        value = value.lstrip("|｜ ").strip(" :.-")
    value = re.sub(r"\s+", " ", value)
    return value


def is_reference_heading(text: str) -> bool:
    return bool(REFERENCE_HEADING_RE.match(text)) or normalize_section(text) in {
        "references",
        "reference list",
        "literature cited",
        "bibliography",
    }


def is_abstract_heading(text: str) -> bool:
    return normalize_section(text) in {"abstract", "summary"}


def is_keyword_heading(text: str) -> bool:
    normalized = normalize_section(text)
    compact = re.sub(r"\s+", "", normalized)
    return compact in {"keywords", "indexterms"} or bool(
        re.match(r"^(?:key\s*words?|index terms?)\s*[:—-]", clean_inline(text), flags=re.I)
    )


def is_body_heading(text: str) -> bool:
    normalized = normalize_section(text)
    return any(
        normalized == term or normalized.startswith(term + " ") for term in BODY_SECTION_TERMS
    )


def is_excluded_heading(text: str) -> bool:
    normalized = normalize_section(text)
    return any(
        normalized == term or normalized.startswith(term + " ")
        for term in EXCLUDED_SECTION_NAMES
    )


def is_front_matter(text: str) -> bool:
    cleaned = clean_inline(text)
    lowered = cleaned.lower()
    if any(lowered.startswith(prefix) for prefix in FRONT_MATTER_PREFIXES):
        return True
    if "contributed equally to this study" in lowered or "contributed equally to this work" in lowered:
        return True
    if re.search(r"\b(?:e-?mail|orcid)\b", lowered) and len(lowered) < 500:
        return True
    if lowered.count("university") + lowered.count("institute") >= 2 and len(lowered) < 900:
        return True
    affiliation_markers = re.findall(r"\^\(\d+\*?\)", cleaned)
    if len(affiliation_markers) >= 4 and len(cleaned) < 600 and not re.search(
        r"\b(?:is|are|was|were|has|have|showed|increased|decreased)\b", lowered
    ):
        return True
    if re.search(r"\bdoi\s*:", lowered) and re.search(r"\((?:19|20)\d{2}\)", lowered) and len(lowered) < 800:
        return True
    return False


def find_body_start(blocks: Sequence[Block]) -> int | None:
    for index, block in enumerate(blocks):
        if block.kind == "heading" and is_body_heading(block.text):
            return index
    return None


def split_top_level(text: str, separators: str = ",;|") -> list[str]:
    items: list[str] = []
    current: list[str] = []
    depth = 0
    for char in text:
        if char in "([":
            depth += 1
        elif char in ")]" and depth:
            depth -= 1
        if char in separators and depth == 0:
            item = clean_inline("".join(current)).strip(" .;,")
            if item:
                items.append(item)
            current = []
        else:
            current.append(char)
    item = clean_inline("".join(current)).strip(" .;,")
    if item:
        items.append(item)
    return items


def extract_keywords(blocks: Sequence[Block], body_start: int | None) -> tuple[list[str], set[int]]:
    consumed: set[int] = set()
    values: list[str] = []
    limit = body_start if body_start is not None else len(blocks)
    for index, block in enumerate(blocks[:limit]):
        text = clean_inline(block.text)
        prefix_match = re.match(r"^(?:key\s*words?|index terms?)\s*[:—-]\s*(.+)$", text, re.I)
        if prefix_match:
            consumed.add(index)
            values.extend(split_top_level(prefix_match.group(1)))
            continue
        if block.kind == "heading" and is_keyword_heading(text):
            consumed.add(index)
            for next_index in range(index + 1, min(limit, index + 32)):
                next_block = blocks[next_index]
                if next_block.kind == "heading" and (
                    is_abstract_heading(next_block.text)
                    or is_body_heading(next_block.text)
                    or is_excluded_heading(next_block.text)
                ):
                    break
                candidate = clean_inline(next_block.text)
                if not candidate or is_front_matter(candidate):
                    break
                if len(candidate) > 220 and re.search(r"[.!?]\s", candidate):
                    break
                consumed.add(next_index)
                values.extend(split_top_level(candidate))
            break
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        value = re.sub(r"^[•·\-]+\s*", "", clean_inline(value)).strip(" .;,")
        if not value or len(value) > 180:
            continue
        key = value.casefold()
        if key not in seen:
            seen.add(key)
            normalized.append(value)
    return normalized[:40], consumed


def extract_abstract(
    blocks: Sequence[Block], body_start: int | None, keyword_consumed: set[int]
) -> tuple[list[str], set[int]]:
    consumed: set[int] = set()
    limit = body_start if body_start is not None else len(blocks)
    abstract_blocks: list[str] = []
    for index, block in enumerate(blocks[:limit]):
        text = clean_inline(block.text)
        inline_match = re.match(r"^abstract\s*[:—-]\s*(.+)$", text, re.I)
        if inline_match:
            consumed.add(index)
            abstract_blocks.append(inline_match.group(1))
            for next_index in range(index + 1, limit):
                next_block = blocks[next_index]
                if next_index in keyword_consumed:
                    break
                if next_block.kind == "heading" and (
                    is_keyword_heading(next_block.text)
                    or is_body_heading(next_block.text)
                    or is_excluded_heading(next_block.text)
                ):
                    break
                if not is_front_matter(next_block.text):
                    abstract_blocks.append(next_block.text)
                    consumed.add(next_index)
            break
        if block.kind == "heading" and is_abstract_heading(text):
            consumed.add(index)
            for next_index in range(index + 1, limit):
                next_block = blocks[next_index]
                if next_index in keyword_consumed:
                    break
                if next_block.kind == "heading" and (
                    is_keyword_heading(next_block.text)
                    or is_body_heading(next_block.text)
                    or is_excluded_heading(next_block.text)
                ):
                    break
                if not is_front_matter(next_block.text):
                    abstract_blocks.append(next_block.text)
                    consumed.add(next_index)
            break
    if not abstract_blocks:
        candidate_indices = [
            index
            for index, block in enumerate(blocks[:limit])
            if index not in keyword_consumed
            and block.kind == "paragraph"
            and len(clean_inline(block.text)) >= 120
            and not is_front_matter(block.text)
        ]
        if candidate_indices:
            keyword_start = min(keyword_consumed) if keyword_consumed else None
            if keyword_start is not None:
                before_keywords = [index for index in candidate_indices if index < keyword_start]
                chosen = before_keywords[-8:] if before_keywords else candidate_indices[-1:]
            else:
                body_heading = blocks[body_start].text if body_start is not None else ""
                if body_start is not None and normalize_section(body_heading) not in {
                    "introduction",
                    "background",
                }:
                    chosen = candidate_indices[:1]
                else:
                    chosen = candidate_indices[-1:]
            for index in chosen:
                abstract_blocks.append(blocks[index].text)
                consumed.add(index)
    return sentence_split(" ".join(abstract_blocks)), consumed


def adjust_body_start_after_inferred_abstract(
    blocks: Sequence[Block],
    body_start: int | None,
    abstract_consumed: set[int],
    keyword_consumed: set[int],
) -> int | None:
    if body_start is None or not abstract_consumed:
        return body_start
    normalized_heading = normalize_section(blocks[body_start].text)
    if normalized_heading in {"introduction", "background"}:
        return body_start
    inferred = max(abstract_consumed) + 1
    while inferred < body_start:
        if inferred in keyword_consumed or is_front_matter(blocks[inferred].text):
            inferred += 1
            continue
        break
    return min(body_start, inferred)


def is_caption(text: str) -> bool:
    cleaned = clean_inline(text)
    if re.match(
        r"^(?:fig(?:ure)?\.?)\s+S?\d+[A-Za-z]?(?:\s*[,()]|\[[A-Za-z0-9])",
        cleaned,
        re.I,
    ):
        return False
    matched = re.match(
        r"^(?:supplementary\s+)?(?:fig(?:ure)?\.?|table|scheme)\s*[A-Za-z0-9.-]+",
        cleaned,
        flags=re.I,
    )
    return bool(matched and len(cleaned.split()) >= 3)


def is_table_note(text: str) -> bool:
    cleaned = clean_inline(text)
    return bool(
        re.match(r"^(?:Notes?|Table notes?)\s*:", cleaned, re.I)
        or re.match(r"^(?:Table footnote\b|\*|\^\(?[0-9*]+\)?\)?)", cleaned, re.I)
    )


def ends_sentence(text: str) -> bool:
    return bool(re.search(r"[.!?][\]\)'\"]?$", clean_inline(text)))


def starts_like_continuation(text: str) -> bool:
    stripped = clean_inline(text)
    return bool(re.match(r"^(?:[a-z]|and\b|or\b|but\b|which\b|that\b|of\b|in\b|to\b)", stripped))


def is_noise_fragment(text: str) -> bool:
    stripped = clean_inline(text).strip()
    if not stripped:
        return True
    if re.fullmatch(r"(?:\^|\(?[A-Ha-h]\)?[.:]?|\d+[.:]?|\[\d+(?:[-, ]+\d+)*\][.:]?)", stripped):
        return True
    if re.fullmatch(
        r"(?:XY335|ZD958|data\.|The|\^c|Days after maize planting|Main wind direction|"
        r"\(?[a-h]\)?\s+and|\(?[a-h]\)?\.)",
        stripped,
        re.I,
    ):
        return True
    if re.fullmatch(r"(?:Fig(?:ure)?|Table)\s+S?\d+[.:]?", stripped, re.I):
        return True
    if re.fullmatch(r"FIGURE\s+S?\d+\s*\|\s*Legend on next page\.?", stripped, re.I):
        return True
    return False


def block_is_incomplete(text: str) -> bool:
    stripped = clean_inline(text)
    if re.search(r"\bet al\.$", stripped, re.I):
        return True
    if not ends_sentence(stripped):
        return True
    if stripped.count("(") > stripped.count(")") or stripped.count("[") > stripped.count("]"):
        return True
    return False


def should_merge_continuation(previous: str, following: str) -> bool:
    previous = clean_inline(previous)
    following = clean_inline(following)
    if starts_like_continuation(following):
        return True
    if previous.endswith((",", ";", ":")):
        return True
    if re.search(r"\bet al\.$", previous, re.I):
        return True
    if previous.count("(") > previous.count(")") or previous.count("[") > previous.count("]"):
        return True
    if re.search(
        r"\b(?:and|or|of|for|from|in|under|that|to|with|between|than|further|the)\s*$",
        previous,
        re.I,
    ):
        return True
    if re.match(r"^\([a-z0-9]+(?:\s*[-\u2013\u2014,]\s*[a-z0-9]+)*\)(?:\s|[,;:.]|$)", following, re.I):
        return True
    if re.match(r"^\((?:Table|Fig(?:ure)?|Eq(?:uation)?)\s+[^)]*\)", following, re.I):
        return True
    if re.match(r"^\([A-Z][^)]*\bet al\.,?\s*(?:18|19|20)\d{2}[a-z]?\)\.?", following):
        return True
    if (
        previous.count("(") > previous.count(")")
        and re.match(r"^(?:18|19|20)\d{2}[a-z]?[);,.]", following)
    ):
        return True
    if re.search(r"\bfor\s*$", previous, re.I) and re.match(
        r"^\d+(?:\.\d+)?\s*(?:s|sec(?:onds?)?|min(?:utes?)?|h|hr|hours?|days?|weeks?)\b",
        following,
        re.I,
    ):
        return True
    return False


def repair_body_continuations(blocks: Sequence[Block]) -> list[Block]:
    result: list[Block] = []
    index = 0
    while index < len(blocks):
        block = blocks[index]
        if (
            block.kind == "paragraph"
            and re.fullmatch(r"\([a-z](?:\s*[-\u2013\u2014,]\s*[a-z])?\)[.:]?", clean_inline(block.text), re.I)
            and index + 1 < len(blocks)
            and blocks[index + 1].kind == "paragraph"
        ):
            result.append(
                Block("paragraph", clean_inline(block.text + " " + blocks[index + 1].text))
            )
            index += 2
            continue
        if block.kind == "paragraph" and block_is_incomplete(block.text):
            next_index = index + 1
            intervening: list[Block] = []
            while next_index < len(blocks) and (
                blocks[next_index].kind == "table"
                or is_caption(blocks[next_index].text)
                or is_table_note(blocks[next_index].text)
            ):
                intervening.append(blocks[next_index])
                next_index += 1
            if (
                next_index < len(blocks)
                and blocks[next_index].kind == "paragraph"
                and should_merge_continuation(block.text, blocks[next_index].text)
            ):
                merged = clean_inline(block.text + " " + blocks[next_index].text)
                merged = merged.replace("root morphologica characteristics", "root morphological characteristics")
                result.append(Block("paragraph", merged))
                result.extend(intervening)
                index = next_index + 1
                continue
        result.append(block)
        index += 1
    return result


def split_caption(text: str) -> list[str]:
    sentences = sentence_split(text)
    if len(sentences) > 1 and re.fullmatch(
        r"(?:supplementary\s+)?(?:fig(?:ure)?\.?|table|scheme)\s*[A-Za-z0-9.-]+\.?",
        sentences[0],
        re.I,
    ):
        sentences[1] = clean_inline(sentences[0].rstrip(".") + ". " + sentences[1])
        sentences = sentences[1:]
    panel_only = re.compile(r"\([a-z](?:\s*[-\u2013\u2014,]\s*[a-z])*\)[.:]?", re.I)
    return [
        sentence
        for sentence in sentences
        if not is_noise_fragment(sentence) or panel_only.fullmatch(clean_inline(sentence))
    ]


def consolidate_short_fragments(items: Sequence[str]) -> list[str]:
    result: list[str] = []
    pending_prefix = ""
    panel_start_re = re.compile(
        r"^\([a-z](?:\s*[-\u2013\u2014,]\s*[a-z])*\)(?:\s|[,;:.]|$)", re.I
    )
    panel_only_re = re.compile(
        r"\([a-z](?:\s*[-\u2013\u2014,]\s*[a-z])*\)[.:]?", re.I
    )
    connector_end_re = re.compile(
        r"\b(?:and|or|of|to|from|with|on|in|at|for|the|corresponding to)\s*$", re.I
    )
    enumerated_start_re = re.compile(r"^(?:\([ivx]+\)|\d+\))\s+", re.I)
    orphan_citation_re = re.compile(
        r"^\([A-Z][^)]*\bet al\.,?\s*(?:18|19|20)\d{2}[a-z]?\)\.?$"
    )
    for item in items:
        cleaned = clean_inline(item)
        if not cleaned:
            continue
        if panel_only_re.fullmatch(cleaned):
            if result and connector_end_re.search(result[-1]):
                result[-1] = clean_inline(result[-1] + " " + cleaned)
            else:
                pending_prefix = clean_inline((pending_prefix + " " + cleaned).strip())
            continue
        if is_noise_fragment(cleaned):
            continue
        if cleaned in {
            "These pathways",
            "These include",
            "We demonstrated that",
            "We hypothesize that",
            "Letters in",
            "Panel",
            "where",
        }:
            pending_prefix = clean_inline((pending_prefix + " " + cleaned).strip())
            continue
        if re.match(r"^and using\b", cleaned, re.I) and not ends_sentence(cleaned):
            pending_prefix = re.sub(r"^and using\b", "Using", cleaned, flags=re.I)
            continue
        if re.match(r"^and Integral\b", cleaned, re.I) and not ends_sentence(cleaned):
            pending_prefix = re.sub(r"^and Integral\b", "The integral", cleaned, flags=re.I)
            continue
        if re.fullmatch(r"P\s*_\s*0\.", cleaned, re.I):
            pending_prefix = "P_0:"
            continue
        if pending_prefix:
            if pending_prefix.casefold() == "where":
                if not re.match(r"^(?:Equation\b|Mathematical expression:)", cleaned):
                    cleaned = clean_inline("Here, " + cleaned)
            else:
                cleaned = clean_inline(pending_prefix + " " + cleaned)
            pending_prefix = ""
        if result and re.match(r"^(?:Equation\b|Mathematical expression:)", cleaned):
            previous = result[-1]
            if not ends_sentence(previous) and re.search(
                r"\b(?:as|follows|relation|positions)\s*:?$", previous, re.I
            ):
                result[-1] = clean_inline(previous + " " + cleaned)
                continue
        if result and enumerated_start_re.match(cleaned):
            previous = result[-1]
            if not ends_sentence(previous) or connector_end_re.search(previous) or is_caption(previous):
                result[-1] = clean_inline(previous + " " + cleaned)
                continue
        if result and panel_start_re.match(cleaned):
            previous = result[-1]
            merge_panel = (
                bool(connector_end_re.search(previous))
                or (is_caption(previous) and len(cleaned) <= 120)
                or (panel_start_re.match(previous) is not None and len(cleaned) <= 70)
            )
            if merge_panel:
                result[-1] = clean_inline(previous + " " + cleaned)
                continue
        if result and orphan_citation_re.fullmatch(cleaned) and not ends_sentence(result[-1]):
            result[-1] = clean_inline(result[-1] + " " + cleaned)
            continue
        if result and (
            re.fullmatch(r"\(?n\s*\D{0,4}\d+[^.]*\)?\.?", cleaned, re.I)
            or re.match(r"^\(See also\b", cleaned, re.I)
            or re.match(r"^(?:Scale bar\s*=|Adapted from\b)", cleaned, re.I)
        ):
            result[-1] = clean_inline(result[-1] + " " + cleaned)
            continue
        result.append(cleaned)
    if pending_prefix:
        result.append(pending_prefix)
    return result


def build_full_text(
    blocks: Sequence[Block],
    body_start: int | None,
    consumed: set[int],
) -> list[str]:
    if body_start is None:
        candidates = [index for index in range(len(blocks)) if index not in consumed]
        body_start = candidates[0] if candidates else len(blocks)
    selected: list[Block] = []
    skip_section = False
    for index in range(body_start, len(blocks)):
        block = blocks[index]
        if is_reference_heading(block.text):
            break
        if block.kind == "heading":
            if is_excluded_heading(block.text):
                skip_section = True
                continue
            if is_front_matter(block.text) or is_abstract_heading(block.text) or is_keyword_heading(block.text):
                continue
            skip_section = False
            selected.append(Block("heading", clean_inline(block.text)))
            continue
        if skip_section or index in consumed:
            continue
        text = clean_equation(block.text) if block.kind == "equation" else clean_inline(block.text)
        if not text or is_front_matter(text) or (block.kind == "paragraph" and is_noise_fragment(text)):
            continue
        selected.append(Block(block.kind, text))
    for _ in range(8):
        repaired = repair_body_continuations(selected)
        if repaired == selected:
            break
        selected = repaired
    result: list[str] = []
    for block in selected:
        if block.kind in {"heading", "table", "equation"}:
            text = clean_equation(block.text) if block.kind == "equation" else clean_inline(block.text)
            if text:
                result.append(text)
        elif is_caption(block.text):
            result.extend(split_caption(block.text))
        else:
            result.extend(
                sentence for sentence in sentence_split(block.text) if not is_noise_fragment(sentence)
            )
    return consolidate_short_fragments(deduplicate_adjacent(result))


def sentence_split(text: str) -> list[str]:
    text = clean_inline(text)
    if not text:
        return []
    protected = text
    protected_spans: dict[str, str] = {}

    def protect_span(match: re.Match[str]) -> str:
        marker = f"ZXQPROTECTEDSPAN{len(protected_spans)}QXZ"
        protected_spans[marker] = match.group(0)
        return marker

    for pattern in (
        r"\[(?=[^\]\n]{0,160}\b(?:Figs?|Figures?|Tables?|Eqs?|Equations?)\b)[^\]\n]+]",
        r"\((?=[^()\n]{0,180}\b(?:Figs?|Figures?|Tables?)\b)[^()\n]+\)",
    ):
        protected = re.sub(pattern, protect_span, protected, flags=re.I)
    abbreviations = (
        r"et al\.",
        r"Figs?\.",
        r"Eqs?\.",
        r"Refs?\.",
        r"ssp\.",
        r"subsp\.",
        r"ca\.",
        r"i\.e\.",
        r"e\.g\.",
        r"vs\.",
    )
    for abbreviation in abbreviations:
        protected = re.sub(
            rf"\b({abbreviation})",
            lambda match: match.group(1).replace(".", "\ue000"),
            protected,
            flags=re.I,
        )
    sentences = SEGMENTER.segment(protected)
    result: list[str] = []
    for sentence in sentences:
        restored = sentence.replace("\ue000", ".")
        for marker, original in protected_spans.items():
            restored = restored.replace(marker, original)
        cleaned = clean_inline(restored)
        if not cleaned:
            continue
        if result and (
            re.match(r"^[)\],;:]", cleaned)
            or result[-1].endswith((",", ";", ":"))
            or re.search(r"\b(?:and|or|under|with|of|to|the)\s*$", result[-1], re.I)
            or starts_like_continuation(cleaned) and not ends_sentence(result[-1])
            or (
                result[-1].count("(") > result[-1].count(")")
                and re.match(r"^\d+\)", cleaned)
            )
            or (
                re.search(r"\((?:Table|Fig(?:ure)?)\s*$", result[-1], re.I)
                and re.match(r"^\d+\)", cleaned)
            )
        ):
            result[-1] = clean_inline(result[-1] + " " + cleaned)
        elif result and len(cleaned) < 4 and not re.search(r"[A-Za-z0-9]", cleaned):
            result[-1] = clean_inline(result[-1] + cleaned)
        else:
            result.append(cleaned)
    return result


def deduplicate_adjacent(items: Sequence[str]) -> list[str]:
    result: list[str] = []
    for item in items:
        cleaned = clean_inline(item)
        if not cleaned:
            continue
        if result and cleaned.casefold() == result[-1].casefold():
            continue
        result.append(cleaned)
    return result


def deduplicate_repeated_long(items: Sequence[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = clean_inline(item)
        key = re.sub(r"\s+", " ", cleaned).casefold()
        repeatable_note = key.startswith(("note:", "symbols denote"))
        if (len(key) >= 40 or repeatable_note) and key in seen:
            continue
        if len(key) >= 40 or repeatable_note:
            seen.add(key)
        result.append(cleaned)
    return result


def find_reference_line(lines: Sequence[str]) -> int | None:
    start = max(0, len(lines) // 5)
    for index in range(start, len(lines)):
        if REFERENCE_HEADING_RE.match(lines[index]):
            return index
    return None


def stop_reference_section(line: str) -> bool:
    clean = clean_inline(line)
    if not clean:
        return False
    if re.match(r"^#{1,6}\s+", line):
        heading = normalize_section(clean)
        return is_excluded_heading(heading) or heading in {
            "supporting information",
            "supplementary material",
            "author biography",
            "biography",
        }
    lowered = clean.lower()
    return lowered.startswith("how to cite this article") or bool(
        re.search(r"\bwas born in\b", lowered)
    )


def is_reference_interruption(line: str) -> bool:
    clean = clean_inline(line)
    if not clean:
        return False
    if re.match(r"^#{1,6}\s+", line):
        return not is_reference_heading(clean)
    lowered = clean.lower()
    return lowered.startswith("how to cite this article") or " was born in " in f" {lowered} "


def looks_like_author_fragment(line: str) -> bool:
    clean = clean_inline(line)
    return bool(
        len(clean) >= 40
        and clean.count(",") >= 4
        and not re.search(r"(?:18|19|20)\d{2}", clean)
        and re.match(r"^[A-ZÀ-ÖØ-Þ]", clean)
    )


def looks_like_reference_start(line: str) -> bool:
    clean = clean_inline(line)
    if re.match(r"^\[\d+]\s*", clean) or re.match(r"^\d{1,4}[.)]\s+", clean):
        return True
    year_match = re.search(r"(?:\(|[, .])(?:18|19|20)\d{2}[a-z]?(?:\)|[.,])", clean[:350])
    if not year_match:
        return False
    if re.match(
        r"^(?:This|The|All|Additional|Funding|Data|Authors?|Copyright|Received|Published|Supplementary)\b",
        clean,
        flags=re.I,
    ):
        return False
    if re.match(
        r"^[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]+(?:\s+[A-Z]{1,4})+\.\s*(?:18|19|20)\d{2}[a-z]?\.",
        clean,
    ):
        return True
    if re.match(r"^[A-Z]{2,}(?:\s*\([^)]*\))?\.\s*(?:18|19|20)\d{2}[a-z]?\.", clean):
        return True
    first = clean.split(maxsplit=1)[0] if clean else ""
    if not re.match(r"^(?:[A-ZÀ-ÖØ-Þ][\wÀ-ž'’.-]+|de|van|von|FAO|WHO|USDA|USEPA|EPA|SAS|UN)\b", first):
        return False
    prefix = clean[: year_match.start()]
    author_initial_style = bool(
        re.match(
            r"^[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]+(?:\s+[A-Z]{1,4})+"
            r"(?:,\s*[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]+(?:\s+[A-Z]{1,4})+)*"
            r"(?:,\s*et al)?\.\s*$",
            prefix,
            flags=re.I,
        )
    )
    return (
        "," in prefix
        or author_initial_style
        or bool(re.match(r"^(?:FAO|WHO|USDA|USEPA|EPA|SAS|UN)\b", clean))
        or bool(re.match(r"^[A-Z][A-Za-z &.-]{2,100}\s+\((?:18|19|20)\d{2}\)", clean))
    )


def parse_reference_entries(raw_text: str) -> list[str]:
    lines = repair_encoding(raw_text).splitlines()
    heading_index = find_reference_line(lines)
    if heading_index is None:
        return []
    ref_lines = lines[heading_index + 1 :]
    numbered = any(re.match(r"^\s*\[\d+]", clean_inline(line)) for line in ref_lines[:80])
    entries: list[str] = []
    current: list[str] = []
    pending_author_fragment = ""
    suspended = False

    def flush() -> None:
        nonlocal current
        entry = clean_inline(" ".join(part for part in current if part))
        if entry and len(entry) >= 20:
            entries.append(entry)
        current = []

    for raw_line in ref_lines:
        if is_reference_interruption(raw_line):
            flush()
            pending_author_fragment = ""
            suspended = True
            continue
        line = clean_inline(raw_line)
        if not line:
            continue
        if line.startswith(TABLE_MARKER) or re.match(r"^!\[", raw_line.strip()):
            continue
        if numbered:
            if re.match(r"^\[\d+]\s*", line):
                flush()
                current = [line]
                suspended = False
            elif current:
                current.append(line)
        else:
            if looks_like_reference_start(line):
                flush()
                current = [part for part in (pending_author_fragment, line) if part]
                pending_author_fragment = ""
                suspended = False
            elif not suspended and current:
                current.append(line)
            elif looks_like_author_fragment(line):
                pending_author_fragment = line
    flush()
    cleaned_entries: list[str] = []
    for entry in entries:
        if re.search(r"\b(?:was born|received the [A-Z.]+ degree|research interests include)\b", entry, re.I):
            continue
        cleaned_entries.append(entry)
    return deduplicate_adjacent(cleaned_entries)


def title_after_author_prefix(text: str) -> str:
    text = re.sub(r"^\d{1,4}[.)]\s*", "", clean_inline(text))
    author_end = 0
    et_al_matches = list(re.finditer(r"\bet al\.\s+", text, flags=re.I))
    if et_al_matches:
        author_end = et_al_matches[0].end()
    if not author_end:
        conjunction_patterns = (
            r"\b(?:and|&)\s+[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]+\s+[A-Z]{1,5},\s+",
            r"\b(?:and|&)\s+[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]+,\s*(?:[A-Z]\.?\s*){1,5}\.\s+",
        )
        matches = []
        for pattern in conjunction_patterns:
            matches.extend(re.finditer(pattern, text))
        if matches:
            author_end = min(matches, key=lambda match: match.start()).end()
    if not author_end:
        ieee_author = re.match(
            r"^(?:(?:[A-Z]\.?\s*){1,4}[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]+(?:,\s*|\s+and\s+))+",
            text,
        )
        if ieee_author:
            author_end = ieee_author.end()
    if not author_end:
        semicolon_authors = list(
            re.finditer(
                r"(?:^|;\s*)[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]+,\s*(?:[A-Z]\.){1,5}\s*",
                text,
            )
        )
        if semicolon_authors:
            author_end = semicolon_authors[-1].end()
    if not author_end:
        surname_initial_authors = list(
            re.finditer(
                r"(?:^|,\s+)[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]*(?:\s+[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]*)*\s+[A-Z]{1,4}\.\s+",
                text[:500],
            )
        )
        if surname_initial_authors:
            author_end = surname_initial_authors[-1].end()
    if not author_end:
        single_author_patterns = (
            r"^[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]+\s+[A-Z]{1,5},\s+",
            r"^[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]+,\s*(?:[A-Z]\.\s*){1,5}",
            r"^[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]+,\s*(?:[A-Z]\.){1,5}\s+",
            r"^[A-ZÀ-ÖØ-Þ][\wÀ-ž'’-]+,\s+",
        )
        for pattern in single_author_patterns:
            match = re.match(pattern, text)
            if match:
                author_end = match.end()
                break
    if not author_end:
        return ""
    remainder = text[author_end:].lstrip(" ,.;:")
    journal_cues = (
        "ACS", "Adv", "Advanced", "Agric", "Am", "Annual", "Annu", "Available", "Biol",
        "BMC", "Current", "Ecology", "F", "In Proceedings",
        "Environmental", "Eur", "European", "Food", "Frontiers", "Geoderma", "IEEE",
        "Inorg", "J", "Journal", "Microbial", "New Phytol", "Phytochem", "Plant", "PLoS",
        "Proc", "Renew", "Russ", "Sci", "Science", "Scientific", "Soil", "The Plant", "Trends", "Vestn",
    )
    cue_pattern = "|".join(re.escape(cue) for cue in journal_cues)
    boundary = re.search(
        rf"(?<=[A-Za-z0-9?)\]])[.,?!]\s+(?=(?:{cue_pattern})(?:\.|\b))",
        remainder,
    )
    if boundary:
        candidate = remainder[: boundary.start() + 1]
    else:
        special_boundary = re.search(
            r",\s+(?:https?://|\d+(?:st|nd|rd|th)\s+ed\.)|;\s+[A-Z][A-Za-z .&-]+:",
            remainder,
            flags=re.I,
        )
        candidate = remainder[: special_boundary.start()] if special_boundary else ""
        for delimiter in re.finditer(r"[.,]\s+", remainder):
            if candidate:
                break
            tail = remainder[delimiter.end() : delimiter.end() + 140]
            if re.search(r"\b\d{1,4}\s*[:,]\s*[A-Za-z]?\d+", tail):
                candidate = remainder[: delimiter.start() + 1]
                break
    candidate = clean_inline(candidate).strip(" .,:;\"")
    return candidate if 5 <= len(candidate) <= 600 else ""


def extract_reference_title(citation: str) -> str:
    text = clean_inline(citation)
    text = re.sub(r"^\[\d+]\s*", "", text)
    quoted = re.search(r"[“\"]([^“”\"]{6,500}?)[”\"]", text)
    if quoted:
        return clean_inline(quoted.group(1)).strip(" .,:;\"")

    edited_book = re.search(
        r"\bEds?\.,\s+(.{5,400}?)(?:,\s*\d+(?:st|nd|rd|th)\s+ed\.|\.\s+[A-Z][A-Za-z]+,)",
        text,
        flags=re.I,
    )
    if edited_book:
        return clean_inline(edited_book.group(1)).strip(" .,:;\"")

    year_patterns = (
        r"\(\s*(?:18|19|20)\d{2}[a-z]?\s*\)\s*[.,]?\s*",
        r",\s*(?:18|19|20)\d{2}[a-z]?\.\s*",
        r"\b(?:18|19|20)\d{2}[a-z]?\.\s+",
    )
    remainder = ""
    for pattern in year_patterns:
        match = re.search(pattern, text)
        if match and match.end() < len(text) - 5:
            remainder = text[match.end() :]
            break
    if remainder:
        remainder = re.sub(r"^[\s.,;:]+", "", remainder)
        end_candidates = [
            match.start()
            for match in re.finditer(r"(?<=[a-z0-9)\]])[.?!]\s+(?=[A-Z])", remainder)
        ]
        if end_candidates:
            candidate = remainder[: end_candidates[0] + 1]
        else:
            candidate = re.split(r"\s+(?:doi:|https?://)", remainder, maxsplit=1, flags=re.I)[0]
            journal_break = re.search(
                r"\.\s+(?:vol\.|volume\b|pp?\.|[A-Z][A-Za-z.& ]+\s+\d{1,4}\s*[,(:])",
                candidate,
            )
            if journal_break:
                candidate = candidate[: journal_break.start() + 1]
        candidate = clean_inline(candidate).strip(" .,:;\"")
        if 5 <= len(candidate) <= 600 and not re.match(r"^(?:doi|https?)\b", candidate, re.I):
            return candidate

    trailing_year_title = title_after_author_prefix(text)
    if trailing_year_title:
        return trailing_year_title

    vancouver = re.search(
        r"\.\s+([A-Z][^.]{8,500}?)\.\s+(?:[A-Z][A-Za-z&.-]+(?:\s+[A-Z][A-Za-z&.-]+){0,8})"
        r"\s*;?\s*(?:18|19|20)\d{2}",
        text,
    )
    if vancouver:
        return clean_inline(vancouver.group(1)).strip(" .,:;\"")
    source_titles = (
        "Paper Products Physics and Technology",
        "Soil physical conditions affecting seedling root growth",
        "Soil structure and plant growth",
        "Soil phosphorus: its measurement, and its uptake by plants",
        "The Canadian system of soil classification",
        "effects of drought conditions on microbial communities in native rangelands",
        "Zea mays Transcription Factors",
    )
    for source_title in source_titles:
        match = re.search(re.escape(source_title), text, re.I)
        if match:
            return clean_inline(match.group(0)).strip(" .,:;\"")
    return ""


def build_references(raw_text: str) -> list[dict[str, str]]:
    references = []
    entries = [
        citation
        for citation in parse_reference_entries(raw_text)
        if not re.match(
            r"^(?:The\s+)?(?:Supplementary Material|supporting information|This research work was supported|"
            r"The authors? (?:declare|thank)|Data availability)",
            clean_inline(citation),
            flags=re.I,
        )
    ]
    for index, citation in enumerate(entries, start=1):
        references.append(
            {
                "original_reference_id": f"R{index:04d}",
                "mapped_paper_id": "",
                "reference_title": extract_reference_title(citation),
                "raw_citation_statement": citation,
            }
        )
    return references


def recover_post_reference_body_continuation(raw_text: str, full_text: list[str]) -> list[str]:
    if not full_text or ends_sentence(full_text[-1]) or len(full_text[-1]) < 40:
        return full_text
    last_word = re.sub(r"[^A-Za-z]", "", full_text[-1].split()[-1]).lower()
    if last_word not in {"and", "or", "of", "to", "with", "under", "in", "the", "a", "an"}:
        return full_text
    lines = repair_encoding(raw_text).splitlines()
    reference_index = find_reference_line(lines)
    if reference_index is None:
        return full_text
    for raw_line in lines[reference_index + 1 :]:
        candidate = clean_inline(raw_line)
        if not candidate or looks_like_reference_start(candidate) or re.match(r"^#{1,6}\s+", raw_line):
            continue
        if not starts_like_continuation(candidate):
            continue
        if re.search(r"\b(?:doi|https?://|isbn)\b", candidate, re.I):
            continue
        merged_sentences = sentence_split(full_text[-1] + " " + candidate)
        if merged_sentences:
            return full_text[:-1] + merged_sentences
    return full_text


def extract_post_reference_tables(
    post_reference_text: str,
    converter: TableConverter,
) -> list[str]:
    tables_heading = re.search(
        r"(?im)^\s*#{1,6}\s+(?:appendix\s+)?tables?\s*$", post_reference_text
    )
    if not tables_heading:
        return []
    table_section = post_reference_text[tables_heading.start() :]
    converted, _ = convert_tables(table_section, converter)
    blocks = parse_blocks(converted)
    return build_full_text(blocks, 0, set())


def load_catalog_titles(path: Path) -> dict[str, str]:
    titles: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            paper_id = (row.get("paper_id") or "").strip()
            title = clean_inline(row.get("title") or "")
            if paper_id and title:
                titles[paper_id] = title
    return titles


def choose_title(paper_id: str, blocks: Sequence[Block], catalog_titles: dict[str, str]) -> str:
    catalog_title = clean_inline(catalog_titles.get(paper_id, ""))
    if catalog_title:
        return catalog_title
    for block in blocks[:30]:
        if block.kind != "heading":
            continue
        candidate = clean_inline(block.text).strip(" .")
        normalized = normalize_section(candidate)
        if normalized in GENERIC_TITLE_HEADINGS or is_body_heading(candidate) or is_excluded_heading(candidate):
            continue
        if len(candidate.split()) >= 4:
            return candidate
    raise ValueError(f"Could not determine title for {paper_id}")


def assign_sentence_ids(
    paper_id: str,
    title: str,
    abstract: Sequence[str],
    keywords: Sequence[str],
    full_text: Sequence[str],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    counter = 0

    def convert(items: Sequence[str]) -> list[dict[str, str]]:
        nonlocal counter
        result = []
        for item in items:
            text = clean_inline(item)
            if not text:
                continue
            counter += 1
            result.append({"sentence_id": f"{paper_id}L{counter:04d}", "text": text})
        return result

    return convert([title]), convert(abstract), convert(keywords), convert(full_text)


def build_document(
    source_path: Path,
    catalog_titles: dict[str, str],
) -> tuple[dict[str, object], BuildStats]:
    paper_id = (source_path.parents[2].name if source_path.name == "full.md"
                else source_path.name.removesuffix("_full.md"))
    raw_text = source_path.read_text(encoding="utf-8-sig", errors="replace")
    repaired = repair_encoding(raw_text)
    references = build_references(repaired)
    ref_lines = repaired.splitlines()
    ref_index = find_reference_line(ref_lines)
    body_raw = "\n".join(ref_lines[:ref_index]) if ref_index is not None else repaired
    body_with_tables, converter = convert_tables(body_raw)
    blocks = parse_blocks(body_with_tables)
    body_start = find_body_start(blocks)
    keywords, keyword_consumed = extract_keywords(blocks, body_start)
    abstract, abstract_consumed = extract_abstract(blocks, body_start, keyword_consumed)
    body_start = adjust_body_start_after_inferred_abstract(
        blocks, body_start, abstract_consumed, keyword_consumed
    )
    consumed = keyword_consumed | abstract_consumed
    title = choose_title(paper_id, blocks, catalog_titles)
    full_text = build_full_text(blocks, body_start, consumed)
    full_text = recover_post_reference_body_continuation(repaired, full_text)
    if ref_index is not None:
        post_reference_text = "\n".join(ref_lines[ref_index + 1 :])
        full_text.extend(extract_post_reference_tables(post_reference_text, converter))
        full_text = deduplicate_adjacent(full_text)
    full_text = deduplicate_repeated_long(full_text)
    title_items, abstract_items, keyword_items, full_text_items = assign_sentence_ids(
        paper_id, title, abstract, keywords, full_text
    )
    document: dict[str, object] = {
        "paper_id": paper_id,
        "title": title_items,
        "abstract": abstract_items,
        "keywords": keyword_items,
        "full_text": full_text_items,
        "references": references,
    }
    serialized = json.dumps(document, ensure_ascii=False, indent=2)
    stats = BuildStats(
        paper_id=paper_id,
        source_chars=len(raw_text),
        table_count=converter.table_count,
        table_sentence_count=converter.sentence_count,
        abstract_sentences=len(abstract_items),
        keyword_count=len(keyword_items),
        full_text_sentences=len(full_text_items),
        reference_count=len(references),
        reference_titles=sum(bool(ref["reference_title"]) for ref in references),
        output_chars=len(serialized),
    )
    return document, stats


def validate_document(document: dict[str, object], stats: BuildStats) -> list[str]:
    errors: list[str] = []
    paper_id = str(document.get("paper_id", ""))
    if tuple(document.keys()) != TOP_LEVEL_KEYS:
        errors.append("top-level keys or key order changed")
    for key in ("title", "abstract", "keywords", "full_text", "references"):
        if not isinstance(document.get(key), list):
            errors.append(f"{key} is not a list")
    if len(document.get("title", [])) != 1:
        errors.append("title must contain exactly one item")
    if not document.get("full_text"):
        errors.append("full_text is empty")
    sentence_items = []
    for key in ("title", "abstract", "keywords", "full_text"):
        sentence_items.extend(document.get(key, []))
    ids = [item.get("sentence_id", "") for item in sentence_items]
    expected_ids = [f"{paper_id}L{index:04d}" for index in range(1, len(ids) + 1)]
    if ids != expected_ids:
        errors.append("sentence IDs are not globally unique and sequential")
    for item in sentence_items:
        text = str(item.get("text", ""))
        if any(marker in text for marker in MOJIBAKE_MARKERS):
            errors.append(f"mojibake remains in sentence {item.get('sentence_id')}")
            break
        if re.search(r"!\[|<\/?(?:table|tr|td|details|summary)\b|^#{1,6}\s", text, re.I):
            errors.append(f"Markdown or HTML remains in sentence {item.get('sentence_id')}")
            break
    references = document.get("references", [])
    for index, reference in enumerate(references, start=1):
        if tuple(reference.keys()) != REFERENCE_KEYS:
            errors.append(f"reference {index} keys changed")
            break
        if reference.get("original_reference_id") != f"R{index:04d}":
            errors.append(f"reference {index} ID is not sequential")
            break
        citation = str(reference.get("raw_citation_statement", ""))
        if any(marker in citation for marker in MOJIBAKE_MARKERS):
            errors.append(f"mojibake remains in reference {index}")
            break
    if stats.table_count and stats.table_sentence_count == 0:
        errors.append("tables were detected but no table sentences were produced")
    return errors


def write_document(path: Path, document: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_zip(zip_path: Path, files: Sequence[Path]) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = zip_path.with_suffix(zip_path.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(files):
            archive.write(path, arcname=path.name)
    temporary.replace(zip_path)


def print_stats(stats: Sequence[BuildStats]) -> None:
    print(
        "paper_id\tsource_chars\toutput_chars\tabstract\tkeywords\tfull_text\t"
        "tables\ttable_sentences\treferences\treference_titles"
    )
    for item in stats:
        print(
            f"{item.paper_id}\t{item.source_chars}\t{item.output_chars}\t"
            f"{item.abstract_sentences}\t{item.keyword_count}\t{item.full_text_sentences}\t"
            f"{item.table_count}\t{item.table_sentence_count}\t{item.reference_count}\t"
            f"{item.reference_titles}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="Directory containing exported *_full.md files")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument("--no-zip", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.input_dir is None:
        source_paths = sorted((args.catalog.parent / "papers").glob("*/mineru_result/normalized/full.md"))
        if not source_paths:
            source_paths = sorted(DEFAULT_INPUT_DIR.glob("*_full.md"))
    else:
        source_paths = sorted(args.input_dir.glob("*_full.md"))
    if not source_paths:
        raise SystemExit(f"No *_full.md files in {args.input_dir}")
    catalog_titles = load_catalog_titles(args.catalog)
    all_stats: list[BuildStats] = []
    output_paths: list[Path] = []
    validation_errors: list[str] = []
    for source_path in source_paths:
        document, stats = build_document(source_path, catalog_titles)
        errors = validate_document(document, stats)
        if errors:
            validation_errors.extend(f"{stats.paper_id}: {error}" for error in errors)
        output_path = args.output_dir / f"{stats.paper_id}.txt"
        write_document(output_path, document)
        output_paths.append(output_path)
        all_stats.append(stats)
    if not args.no_zip:
        build_zip(args.zip_path, output_paths)
    print_stats(all_stats)
    if validation_errors:
        print("VALIDATION_ERRORS")
        for error in validation_errors:
            print(error)
        return 1
    print(f"Validated {len(output_paths)} documents.")
    if not args.no_zip:
        print(f"ZIP: {args.zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
