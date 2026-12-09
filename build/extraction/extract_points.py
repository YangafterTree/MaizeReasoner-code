#!/usr/bin/env python3
"""Generate validated source-linked passage points with DeepSeek."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from openai import AsyncOpenAI


PROJECT_ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_DATABASE_ROOT = (
    PROJECT_ROOT / "paper_database"
)
PROMPT_ROOT = Path(__file__).resolve().parent / "prompts"
DEFAULT_MODEL = "deepseek-v4-flash"
CITED_CLAIM_INVARIANT = """

Additional cited-claim evidence rule:
- Treat author-endorsed statements about cited prior research as academic claims of
  the current paper. Do not discard a maize-relevant claim merely because the text
  presents prior work, contains citation markers, or appears in a background section.
- Retain an endorsed cited claim when the claim contributes a maize biological
  mechanism, process, relationship, interpretation, or conclusion.
- A cited claim may be excluded only when the paper explicitly rejects the claim, the
  claim is non-maize with no explicit maize connection, or the claim is otherwise
  ineligible as method-only, mathematical, administrative, or non-biological content.
""".strip()
ALLOWED_SOURCES = ("title", "abstract", "full_text", "figure")
ALLOWED_PATHWAYS = (
    "root_uptake",
    "root_assimilation",
    "xylem_transport",
    "leaf_c4_assimilation",
    "phloem_transport",
    "sink_utilization",
    "remobilization",
)
MERGE_FALLBACK_CANDIDATE_COUNT = 220
MERGE_FALLBACK_CANDIDATE_CHARS = 180000
EXTRACT_SPLIT_ERROR_MARKERS = (
    "response truncated by max_tokens",
    "Unterminated string",
    "candidate_points must be an array",
)
EXTRACT_MAX_SPLIT_DEPTH = 5
REQUEST_POOL_SEMAPHORE: asyncio.Semaphore | None = None
COVERAGE_EXCLUSION_REASONS = {
    "non_maize",
    "method_only",
    "math_only",
    "refuted",
    "non_biological",
    "unsupported",
    "administrative",
    "generic_background",
    "operational_background",
}
NON_ENGLISH_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff"
    r"\u0400-\u052f\u0590-\u05ff\u0900-\u0dff"
    r"\u0e00-\u0e7f\u3040-\u30ff\uac00-\ud7af]"
)
REFERENTIAL_PRONOUN_RE = re.compile(
    r"(?<!-)\b(?:it|its|itself|they|them|their|theirs|themselves|"
    r"this|these|those|former|latter|It|Its|Itself|They|Them|Their|Theirs|"
    r"Themselves|This|These|Those|Former|Latter)\b(?!-)"
)
VAGUE_ENTITY_RE = re.compile(
    r"\b(?:the|this|that|these|those)\s+"
    r"(?:gene|protein|factor|line|treatment|mutant|genotype|pathway|enzyme|"
    r"transporter|compound|hormone|organ|tissue|process|mechanism)\b",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?%?")
PROHIBITED_QUANTITATIVE_RE = re.compile(
    r"%|\b\d+(?:\.\d+)?\s*(?:DAP|days?\s+after\s+pollination|days?|weeks?|months?|years?|hours?|hrs?|"
    r"minutes?|mins?|seconds?|secs?|\u00b0C)\b|"
    r"\b\d+(?:\.\d+)?\s+(?:[numk]?mol|mg|g|kg|ng|cm|mm|m|bp|kb|Mb|Gb|liters?|litres?)\b|"
    r"\bp\s*[<=>]\s*\d|\b(?:sample|population)\s+(?:size|count)\s+(?:of\s+)?\d",
    re.IGNORECASE,
)
MODEL_TEXT_ERROR_RE = re.compile(r"\b([A-Z])\1(?=[a-z])|\ufffd|\u9225|\?\?+")
SENTENCE_INITIAL_DUPLICATE_RE = re.compile(
    r"(^|(?<=[.!?])\s+|(?<=\n))([A-Z])\2(?=[a-z])"
)
MODEL_TEXT_ERROR_RE = re.compile(
    SENTENCE_INITIAL_DUPLICATE_RE.pattern + r"|\ufffd|\?\?+"
)
METHOD_NARRATION_RE = re.compile(
    r"\b(?:we\s+(?:developed|measured|analy[sz]ed|conducted|performed)|"
    r"(?:in\s+)?(?:this|the\s+current|the\s+present)\s+study\b)",
    re.IGNORECASE,
)
PLURAL_REFERENT_NOUNS = (
    "DEGs",
    "alleles",
    "analyses",
    "activities",
    "cells",
    "characteristics",
    "compounds",
    "derivatives",
    "differences",
    "enzymes",
    "factors",
    "findings",
    "fluxes",
    "genes",
    "genotypes",
    "hormones",
    "inputs",
    "interactions",
    "internodes",
    "leaves",
    "lengths",
    "levels",
    "lines",
    "loci",
    "markers",
    "materials",
    "mechanisms",
    "meristems",
    "metabolites",
    "mutants",
    "nuclei",
    "observations",
    "organs",
    "orthologs",
    "oxidoreductases",
    "pathways",
    "phenomena",
    "phenotypes",
    "phytomers",
    "plants",
    "populations",
    "processes",
    "proteins",
    "relationships",
    "results",
    "roots",
    "samples",
    "species",
    "signals",
    "tissues",
    "tillers",
    "traits",
    "transcripts",
    "transporters",
    "treatments",
    "types",
    "unigenes",
    "variants",
    "zones",
)
SINGULAR_REFERENT_NOUNS = (
    "assessment",
    "case",
    "concept",
    "crosstalk",
    "development",
    "differentiation",
    "early meristem genesis process",
    "environment",
    "fusion",
    "hormonal environment",
    "initiation",
    "interactive relationship",
    "migration path",
    "model",
    "movement",
    "network",
    "observation",
    "period",
    "point",
    "potential advantage",
    "phenomenon",
    "phenotype",
    "process",
    "rapid development",
    "rapid root growth",
    "regulatory network",
    "review",
    "root growth phenomenon",
    "sap flow direction",
    "scenario",
    "stable flux interface",
    "stress",
    "system",
    "time",
    "transition",
    "variation",
    "vascular reticulation",
    "way",
)
POSSESSIVE_REFERENT_PHRASES = (
    "abundance",
    "accumulation",
    "activity",
    "activities",
    "biomass",
    "concentration",
    "content",
    "derivative",
    "derivatives",
    "development",
    "effect",
    "effects",
    "expression",
    "function",
    "functions",
    "growth",
    "level",
    "levels",
    "ortholog",
    "orthologs",
    "potential role",
    "potential roles",
    "product",
    "products",
    "response",
    "responses",
    "role",
    "roles",
    "target gene",
    "target genes",
    "target protein",
    "target proteins",
    "target transcript",
    "target transcripts",
    "termination",
    "total biomass",
)


def clean_referential_text(text: str) -> str:
    noun_alt = "|".join(re.escape(noun) for noun in PLURAL_REFERENT_NOUNS)
    singular_alt = "|".join(
        re.escape(noun)
        for noun in sorted(SINGULAR_REFERENT_NOUNS, key=len, reverse=True)
    )
    phrase_alt = "|".join(
        re.escape(phrase)
        for phrase in sorted(POSSESSIVE_REFERENT_PHRASES, key=len, reverse=True)
    )
    text = re.sub(r"\b[Ff]ormer\b", "previous", text)
    text = re.sub(r"\b[Ll]atter\b", "subsequent", text)
    text = re.sub(
        r"\b[Ii]t\s+is\s+inferred\s+that\b",
        "The evidence indicates that",
        text,
    )
    text = re.sub(
        r"\bit\s+is\s+not\b",
        "the active signal is not",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bit\s+is\s+relatively\b",
        "the system is relatively",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bit\s+suggests\b",
        "the evidence suggests",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b[Tt]his\s+(would|may|can|could|should|is|not\s+only|again|"
        r"leads|indicates|represents|suggests|prompts|results|causes|"
        r"stimulates|supports|induces)\b",
        lambda match: f"The evidence {match.group(1)}",
        text,
    )
    text = re.sub(
        r"\bthis\s+was\s+suggested\b",
        "the observation was suggested",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        rf"\b(?:these|those)\s+((?:[A-Za-z0-9+_.-]+\s+){{0,3}}(?:{noun_alt}))\b",
        lambda match: f"the {match.group(1)}",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        rf"\bthis\s+((?:[A-Za-z0-9+_.-]+\s+){{0,3}}(?:{singular_alt}))\b",
        lambda match: f"the {match.group(1)}",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        rf"\b(?:its|their)\s+({phrase_alt})\b",
        lambda match: f"the corresponding {match.group(1)}",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?P<subject>[A-Z][A-Za-z0-9_.-]+(?:\s+and\s+[A-Z][A-Za-z0-9_.-]+"
        r"(?:\s+[A-Za-z]+s)?)?)(?P<middle>[^.]{0,200}?),\s+while\s+they\s+"
        r"(?P<aux>were|are|have|had)\b",
        lambda match: (
            f"{match.group('subject')}{match.group('middle')}, "
            f"while {match.group('subject')} {match.group('aux')}"
        ),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:its|their)\s+immediate\s+derivatives\b",
        "the corresponding immediate derivatives",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\band\s+their\s+([A-Za-z][A-Za-z -]{2,80})",
        r"and corresponding \1",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:its|their)\s+("
        r"(?!(?:and|or|but|may|can|is|are|was|were|has|have|had)\b)"
        r"[A-Za-z][A-Za-z0-9+_.-]*"
        r"(?:\s+(?!(?:and|or|but|may|can|is|are|was|were|has|have|had)\b)"
        r"[A-Za-z][A-Za-z0-9+_.-]*){0,4})",
        lambda match: f"the corresponding {match.group(1)}",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b[Tt]hey\s+(occur|do|are|were|have|had|exhibit|show|"
        r"contribute|allow|suggest|meet|flow|move)\b",
        lambda match: f"the corresponding entities {match.group(1)}",
        text,
    )
    text = re.sub(
        r"\b[Tt]hemselves\b",
        "the corresponding structures",
        text,
    )
    text = re.sub(
        r"\bthose\s+of\b",
        "the corresponding features of",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthose\s+experienced\s+by\b",
        "the conditions experienced by",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthose\s+in\b",
        "the corresponding structures in",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthose\s+originating\b",
        "the corresponding organs originating",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthose\s+between\b",
        "the corresponding internodes between",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthose\s+controlling\b",
        "the corresponding levels controlling",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def conservative_text_compliance(text: str) -> str:
    def replace_percent(match: re.Match[str]) -> str:
        value = float(match.group("value"))
        if value >= 75:
            return "most"
        if value >= 60:
            return "a majority"
        if value >= 40:
            return "about half"
        if value >= 25:
            return "a substantial minority"
        return "a small minority"

    text = text.replace("\ufeff", "")
    text = text.replace("\u00c2\u00b0C", "\u00b0C")
    text = text.replace("\u00e2\u20ac\u201c", "-")
    text = text.replace("\u00e2\u20ac\u201d", "-")
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")
    text = re.sub(
        r"\b(?:more\s+than|over|greater\s+than|at\s+least)\s+"
        r"\d+(?:\.\d+)?\s*(?:times|fold)\s+(?:greater|higher|larger|more)\s+than\b",
        "substantially greater than",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:less\s+than|under|up\s+to)\s+\d+(?:\.\d+)?\s*"
        r"(?:times|fold)\s+(?:lower|less|smaller)\s+than\b",
        "substantially lower than",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:times|fold)\s+"
        r"(greater|higher|larger|more|lower|less|smaller)\b",
        lambda match: (
            "substantially greater"
            if match.group(1).lower() in {"greater", "higher", "larger", "more"}
            else "substantially lower"
        ),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:the\s+)?\d+(?:\.\d+)?\s*(?:and|,)\s*\d+(?:\.\d+)?\s+"
        r"DAP\s+time\s+points?\b",
        "the evaluated developmental time points",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:DAP|days?\s+after\s+pollination)\b",
        "the evaluated developmental stage",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:the\s+)?\d+(?:\.\d+)?(?:\s*(?:m|cm|mm)\s*,\s*"
        r"\d+(?:\.\d+)?\s*(?:m|cm|mm))*\s*,?\s*(?:and\s+)?"
        r"\d+(?:\.\d+)?\s*(?:m|cm|mm)\s+distances?\b",
        "the evaluated distances",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*[-]\s*\d+(?:\.\d+)?\s*mm\s+aggregates?\b",
        "the evaluated aggregate-size class",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b[-+]?\d+(?:\.\d+)?\s*(?:\u00b0C|Celsius)\b",
        "the evaluated temperature",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:bp|kb|Mb|Gb)\b",
        "the evaluated genomic interval",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)\b",
        "the evaluated short time interval",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:days?|weeks?|months?|years?)\b",
        "the evaluated period",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:kg|g|mg|ng)\s*(?:N)?\s*(?:ha[^\s,;)]*)?\b",
        "the evaluated treatment amount",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:liters?|litres?)\b",
        "the evaluated solution volume",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:[numk]?mol)\b",
        "the evaluated concentration",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:cm|mm|m)\b",
        "the evaluated spatial scale",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bp\s*[<=>]\s*\d+(?:\.\d+)?\b",
        "a statistically evaluated relationship",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:sample|population)\s+(?:size|count)\s+(?:of\s+)?\d[\d,]*\b",
        "the evaluated sample set",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:approximately|roughly|nearly|about)\s+(?P<value>\d+(?:\.\d+)?)\s*%",
        replace_percent,
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:an?\s+)?\d+(?:\.\d+)?\s*%\s+(increase|decrease|reduction)\b",
        lambda match: "an increase" if match.group(1).lower() == "increase" else "a decrease",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(increased?|decreased?|reduced?|higher|lower)\s+by\s+\d+(?:\.\d+)?\s*%",
        lambda match: match.group(1),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*%\s+(higher|lower|greater|less)\b",
        lambda match: match.group(1),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*%\s*[\u2013-]\s*\d+(?:\.\d+)?\s*%\s+"
        r"(reduction|increase|decrease)s?\b",
        lambda match: f"substantial {match.group(1)}s",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\b50%\s+silking\b", "mid-silking", text, flags=re.IGNORECASE)
    text = re.sub(r"%Ndff\b", "Ndff", text, flags=re.IGNORECASE)
    text = re.sub(r"\bV%", "base saturation", text)
    text = re.sub(
        r"\((?:\d+(?:\.\d+)?%)\)",
        "",
        text,
    )
    proportion_words = {
        "25": "one-quarter",
        "50": "half",
        "75": "three-quarter",
        "100": "full",
    }
    text = re.sub(
        r"\b(25|50|75|100)\s*%\s+",
        lambda match: proportion_words[match.group(1)] + " ",
        text,
    )
    text = re.sub(
        r"\b\d+(?:\.\d+)?\s*%\s+N\s*\(([^)]+)\)",
        lambda match: f"nitrogen treatment ({match.group(1)})",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:(?:approximately|roughly|nearly|about)\s+)?(?P<value>\d+(?:\.\d+)?)\s*%",
        replace_percent,
        text,
        flags=re.IGNORECASE,
    )
    text = text.replace("%", " percent")
    text = re.sub(r"\b[Ii]n the study,?\s*", "", text)
    text = re.sub(
        r"\bdepending on the study\b",
        "depending on experimental context",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:during|throughout) the study period\b",
        "during the evaluation period",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:over|across) the study period\b",
        "over the evaluation period",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:at|from) the study sites?\b",
        lambda match: "at the evaluated sites" if match.group(0).lower().endswith("sites") else "at the evaluated site",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:the\s+)?(?:results|findings)\s+from\s+this\s+study\b",
        "the findings",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\bthe study results\b", "the findings", text, flags=re.IGNORECASE)
    text = re.sub(r"\byears? of the study\b", "evaluation years", text, flags=re.IGNORECASE)
    text = re.sub(r"\bthe study period\b", "the evaluation period", text, flags=re.IGNORECASE)
    text = re.sub(r"\bthe current study\b", "the current evidence", text, flags=re.IGNORECASE)
    text = re.sub(r"\bthe present study\b", "the current evidence", text, flags=re.IGNORECASE)
    text = re.sub(r"\bthis study\b", "the current evidence", text, flags=re.IGNORECASE)
    text = re.sub(r"\bthis research\b", "the current evidence", text, flags=re.IGNORECASE)
    text = re.sub(r"\bthis gene subset\b", "the gene subset", text, flags=re.IGNORECASE)
    text = re.sub(r"\bthis transcript subset\b", "the transcript subset", text, flags=re.IGNORECASE)
    text = re.sub(r"\bthis plant set\b", "the plant set", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\bthe study\b",
        "the evaluation",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthe\s+\d[\d,]*\s+(secreted\s+proteins?|proteins?|genes?|samples?|lines?)\b",
        lambda match: f"the {match.group(1)} set",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:the\s+)?0\s*[\u2013-]\s*\d+(?:\.\d+)?\s+cm\s+soil\s+(?:layer|depth)\b",
        "the surface soil layer",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bsoil\s+moisture\s+at\s+0\s*[\u2013-]\s*\d+(?:\.\d+)?\s+cm\s+depth\b",
        "surface soil moisture",
        text,
        flags=re.IGNORECASE,
    )
    def replace_depth_range(match: re.Match[str]) -> str:
        start = float(match.group("start"))
        unit = match.group("unit").lower()
        start_meters = start / 100.0 if unit == "cm" else start
        return "the surface soil layer" if start_meters < 0.1 else "the deeper soil layer"

    text = re.sub(
        r"\bthe\s+(?P<start>\d+(?:\.\d+)?)\s*[\u2013-]\s*\d+(?:\.\d+)?\s+"
        r"(?P<unit>cm|m)\s+(?:range|layer|depth)\b",
        replace_depth_range,
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthe\s+(?P<start>\d+(?:\.\d+)?)\s*[\u2013-]\s*\d+(?:\.\d+)?\s+"
        r"(?P<unit>cm|m)(?:\s+soil\s+layer)?\b",
        replace_depth_range,
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthe\s+\+?\d+(?:\.\d+)?\u00b0C\s+and\s+\+?\d+(?:\.\d+)?\u00b0C\s+"
        r"warming scenarios\b",
        "the moderate and stronger warming scenarios",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthe\s+period\s+from\s+\d+\s+to\s+\d+\s+DAP\b",
        "the evaluated developmental period",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthe\s+\d+\s+DAP\s+seeds?\b",
        "the late-development seeds",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthe\s+treatments?\s+receiving\s+\d+(?:\.\d+)?\s+kg\s+N\s+ha[^\s,;]*",
        "the nitrogen-fertilized treatments",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthe\s+\d+(?:\.\d+)?\s+g(?:\s+ae)?\s+ha[^\s,;]*\s+(?:dose|rate)\b",
        "the evaluated treatment dose",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthe\s+\d+\s+parameters?\s+with\s+a\s+Sobol\s+total\s+sensitivity\s+"
        r"index\s*>\s*\d+(?:\.\d+)?\s*%",
        "the sensitive parameters identified by Sobol total sensitivity analysis",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthe\s+0\s*(?:to|[\u2013-])\s*\d+(?:\.\d+)?\s+cm\s+and\s+"
        r"\d+(?:\.\d+)?\s*(?:to|[\u2013-])\s*\d+(?:\.\d+)?\s+cm\s+depths?\b",
        "the surface and deeper soil layers",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bthe\s+0\s*[\u2013-]\s*\d+(?:\.\d+)?\s+and\s+"
        r"\d+(?:\.\d+)?\s*[\u2013-]\s*\d+(?:\.\d+)?\s+cm\s+soil\s+layers?\b",
        "the surface and deeper soil layers",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bTime to 50% germination\s*\(T50%\)",
        "Time to half germination (T50)",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\bT50%", "T50", text, flags=re.IGNORECASE)
    text = SENTENCE_INITIAL_DUPLICATE_RE.sub(
        lambda match: f"{match.group(1)}{match.group(2)}", text
    )
    text = clean_referential_text(text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


@dataclass
class ApiResult:
    payload: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int
    cached_prompt_tokens: int


@dataclass
class PaperResult:
    paper_id: str
    status: str
    passage_count: int = 0
    chunk_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    elapsed_seconds: float = 0.0
    error: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-root", type=Path, default=DEFAULT_DATABASE_ROOT)
    parser.add_argument(
        "--selection-file",
        type=Path,
        help="JSONL paper selection file. Defaults to selected_papers.jsonl under database-root.",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        help="Write the run summary to this path instead of database-root.",
    )
    parser.add_argument(
        "--failure-log",
        type=Path,
        help="Append per-paper failure records to this JSONL file as failures occur.",
    )
    parser.add_argument(
        "--output-layout",
        choices=("content", "paper"),
        default="paper",
        help=(
            "Use content for content-level output, or paper for "
            "papers/<paper_id>/passage_points output."
        ),
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--paper-id", action="append", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--chunk-chars", type=int, default=28000)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument(
        "--request-pool-size",
        type=int,
        default=0,
        help="Maximum number of admitted DeepSeek request attempts; zero disables this limit.",
    )
    parser.add_argument("--paper-concurrency", type=int, default=8)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--postprocess-batch-size", type=int, default=20)
    parser.add_argument("--name-repair-batch-size", type=int, default=1)
    parser.add_argument("--quantitative-batch-size", type=int, default=1)
    parser.add_argument("--compliance-batch-size", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--request-deadline", type=float, default=300.0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--progress-every", type=int, default=5)
    parser.add_argument(
        "--prompt-extract",
        type=Path,
        default=PROMPT_ROOT / "extract_candidates.md",
    )
    parser.add_argument(
        "--prompt-merge",
        type=Path,
        default=PROMPT_ROOT / "merge_passage_points.md",
    )
    parser.add_argument(
        "--prompt-unify",
        type=Path,
        default=PROMPT_ROOT / "unify_names.md",
    )
    parser.add_argument(
        "--prompt-pathways",
        type=Path,
        default=PROMPT_ROOT / "annotate_pathways.md",
    )
    parser.add_argument(
        "--prompt-repair-names",
        type=Path,
        default=PROMPT_ROOT / "repair_referential_names.md",
    )
    parser.add_argument(
        "--prompt-repair-coverage",
        type=Path,
        default=PROMPT_ROOT / "repair_coverage.md",
    )
    parser.add_argument(
        "--prompt-normalize-quantitative",
        type=Path,
        default=PROMPT_ROOT / "normalize_quantitative_relations.md",
    )
    parser.add_argument(
        "--prompt-final-compliance",
        type=Path,
        default=PROMPT_ROOT / "final_compliance.md",
    )
    parser.add_argument(
        "--prompt-resolve-reference",
        type=Path,
        default=PROMPT_ROOT / "resolve_reference_phrase.md",
    )
    return parser.parse_args()


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_number}")
            records.append(value)
    return records


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def clean_text(value: Any) -> str:
    return " ".join(str(value or "").strip().split())


def usage_value(value: Any, name: str) -> int:
    return int(getattr(value, name, 0) or 0)


async def call_json(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    model: str,
    system_text: str,
    prompt_text: str,
    payload: dict[str, Any],
    stage: str,
    max_tokens: int,
    max_retries: int,
    request_deadline: float,
    validator: Any | None = None,
    temperature: float = 0.0,
    event_log_path: Path | None = None,
) -> ApiResult:
    last_error = ""
    payload_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    payload_sha256 = hashlib.sha256(payload_text.encode("utf-8")).hexdigest()
    for attempt in range(max_retries):
        retry_directive = ""
        if attempt:
            retry_directive = (
                "\n\nRETRY DIRECTIVE\n"
                "The previous answer failed structural or evidence validation. Return one complete "
                "valid JSON object, preserve all required IDs, and follow every rule exactly. "
                f"Validation error: {last_error}"
            )
        request_text = prompt_text.rstrip() + retry_directive + "\n\nINPUT_JSON:\n" + payload_text
        content = ""
        finish_reason = ""
        usage_record: dict[str, int] = {}
        try:
            pool_semaphore = REQUEST_POOL_SEMAPHORE
            pool_acquired = False
            if pool_semaphore is not None:
                await pool_semaphore.acquire()
                pool_acquired = True
            try:
                async with semaphore:
                    response = await asyncio.wait_for(
                        client.chat.completions.create(
                            model=model,
                            messages=[
                                {"role": "system", "content": system_text},
                                {"role": "user", "content": request_text},
                            ],
                            temperature=temperature,
                            max_tokens=max_tokens,
                            response_format={"type": "json_object"},
                            extra_body={
                                "thinking": {"type": "disabled"},

                            },
                        ),
                        timeout=request_deadline,
                    )
            finally:
                if pool_acquired and pool_semaphore is not None:
                    pool_semaphore.release()
            content = response.choices[0].message.content or ""
            finish_reason = str(response.choices[0].finish_reason or "")
            details = getattr(response.usage, "prompt_tokens_details", None)
            usage_record = {
                "prompt_tokens": usage_value(response.usage, "prompt_tokens"),
                "completion_tokens": usage_value(response.usage, "completion_tokens"),
                "cached_prompt_tokens": (
                    usage_value(details, "cached_tokens") if details else 0
                ),
            }
            if not content.strip():
                raise ValueError("empty response")
            if finish_reason == "length":
                raise ValueError("response truncated by max_tokens")
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                raise ValueError("response is not a JSON object")
            if validator is not None:
                validator(parsed)
            return ApiResult(
                payload=parsed,
                prompt_tokens=usage_record["prompt_tokens"],
                completion_tokens=usage_record["completion_tokens"],
                cached_prompt_tokens=usage_record["cached_prompt_tokens"],
            )
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            if event_log_path is not None:
                try:
                    append_jsonl(
                        event_log_path,
                        {
                            "logged_at_utc": datetime.now(timezone.utc).isoformat(),
                            "stage": stage,
                            "attempt": attempt + 1,
                            "max_retries": max_retries,
                            "will_retry": attempt + 1 < max_retries,
                            "error": last_error,
                            "finish_reason": finish_reason,
                            "payload_sha256": payload_sha256,
                            "response_text": content,
                            "usage": usage_record,
                        },
                    )
                except OSError as log_exc:
                    last_error = (
                        f"{last_error}; failed to write LLM event log: "
                        f"{type(log_exc).__name__}: {log_exc}"
                    )
            if attempt + 1 < max_retries:
                await asyncio.sleep(min(20.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"{stage} failed after {max_retries} attempts: {last_error}")


def validate_source_records(paper_id: str, records: list[dict[str, Any]]) -> None:
    if not records:
        raise ValueError(f"No source records for {paper_id}")
    seen: set[str] = set()
    for record in records:
        if record.get("paper_id") != paper_id:
            raise ValueError(f"Source paper_id mismatch for {paper_id}")
        sentence_id = clean_text(record.get("sentence_id"))
        source = clean_text(record.get("source"))
        text = clean_text(record.get("text"))
        if not sentence_id or sentence_id in seen:
            raise ValueError(f"Invalid or duplicate sentence ID for {paper_id}: {sentence_id}")
        if source not in ALLOWED_SOURCES or not text:
            raise ValueError(f"Invalid source record for {sentence_id}")
        if NON_ENGLISH_RE.search(text):
            raise ValueError(f"Non-English source record must be normalized first: {sentence_id}")
        seen.add(sentence_id)


def make_chunks(records: list[dict[str, Any]], max_chars: int) -> list[list[dict[str, Any]]]:
    chunks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_chars = 0
    for record in records:
        record_chars = len(str(record["text"])) + len(str(record["sentence_id"])) + 80
        if current and current_chars + record_chars > max_chars:
            chunks.append(current)
            current = []
            current_chars = 0
        current.append(record)
        current_chars += record_chars
    if current:
        chunks.append(current)
    return chunks


def paper_context(records: list[dict[str, Any]]) -> dict[str, Any]:
    titles = [record["text"] for record in records if record["source"] == "title"]
    abstracts = [record["text"] for record in records if record["source"] == "abstract"]
    return {"title": titles[0] if titles else "", "abstract": abstracts}


def validate_candidate_response(
    paper_id: str,
    chunk_index: int,
    response: dict[str, Any],
    allowed_ids: set[str],
    salvage: bool = False,
) -> list[dict[str, Any]]:
    if response.get("paper_id") != paper_id or int(response.get("chunk_index") or 0) != chunk_index:
        raise ValueError("candidate response identifiers do not match")
    values = response.get("candidate_points")
    if not isinstance(values, list):
        raise ValueError("candidate_points must be an array")
    candidates: list[dict[str, Any]] = []
    for value in values:
        if not isinstance(value, dict):
            raise ValueError("candidate point must be an object")
        passage = clean_text(value.get("candidate_passage"))
        if salvage:
            passage = conservative_text_compliance(passage)
        source_ids = value.get("source_sentence_ids")
        if not passage or NON_ENGLISH_RE.search(passage):
            if salvage:
                continue
            raise ValueError("candidate passage is empty or non-English")
        if not isinstance(source_ids, list) or not source_ids:
            if salvage:
                continue
            raise ValueError("candidate source_sentence_ids must be non-empty")
        cleaned_ids = [clean_text(item) for item in source_ids]
        if salvage:
            seen_ids: set[str] = set()
            cleaned_ids = [
                item
                for item in cleaned_ids
                if item in allowed_ids and not (item in seen_ids or seen_ids.add(item))
            ]
            if not cleaned_ids:
                continue
        if len(cleaned_ids) != len(set(cleaned_ids)) or any(
            item not in allowed_ids for item in cleaned_ids
        ):
            raise ValueError("candidate contains invalid or duplicate source IDs")
        candidates.append(
            {"candidate_passage": passage, "source_sentence_ids": cleaned_ids}
        )
    return candidates


def should_split_extract_error(error: Exception) -> bool:
    message = str(error)
    return any(marker in message for marker in EXTRACT_SPLIT_ERROR_MARKERS)


def should_use_candidate_merge_fallback(candidates: list[dict[str, Any]]) -> bool:
    candidate_chars = sum(
        len(str(candidate.get("candidate_passage") or "")) for candidate in candidates
    )
    return (
        len(candidates) > MERGE_FALLBACK_CANDIDATE_COUNT
        or candidate_chars > MERGE_FALLBACK_CANDIDATE_CHARS
    )


def candidate_merge_fallback_points(
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    points: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates, start=1):
        points.append(
            {
                "target_id": f"K{index:04d}",
                "original_passage_point": conservative_text_compliance(
                    clean_text(candidate.get("candidate_passage"))
                ),
                "source_sentence_ids": [
                    clean_text(sentence_id)
                    for sentence_id in candidate.get("source_sentence_ids", [])
                ],
            }
        )
    return points, []


def validate_merge_response(
    paper_id: str,
    response: dict[str, Any],
    candidates: list[dict[str, Any]],
    all_source_ids: set[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    if response.get("paper_id") != paper_id:
        raise ValueError("merge paper_id mismatch")
    points_raw = response.get("passage_points")
    excluded_raw = response.get("excluded_candidate_ids")
    if not isinstance(points_raw, list) or not isinstance(excluded_raw, list):
        raise ValueError("merge arrays are missing")
    points: list[dict[str, Any]] = []
    target_ids: list[str] = []
    for index, value in enumerate(points_raw, start=1):
        if not isinstance(value, dict):
            raise ValueError("passage point must be an object")
        target_id = clean_text(value.get("target_id"))
        expected_target_id = f"K{index:04d}"
        passage = clean_text(value.get("original_passage_point"))
        source_ids = value.get("source_sentence_ids")
        if target_id != expected_target_id:
            raise ValueError(f"Expected target_id {expected_target_id}, found {target_id}")
        if not passage or NON_ENGLISH_RE.search(passage):
            raise ValueError(f"Invalid original passage: {target_id}")
        if not isinstance(source_ids, list) or not source_ids:
            raise ValueError(f"Missing source IDs: {target_id}")
        cleaned_ids = [clean_text(item) for item in source_ids]
        if len(cleaned_ids) != len(set(cleaned_ids)) or any(
            item not in all_source_ids for item in cleaned_ids
        ):
            raise ValueError(f"Invalid source IDs: {target_id}")
        target_ids.append(target_id)
        points.append(
            {
                "target_id": target_id,
                "original_passage_point": passage,
                "source_sentence_ids": cleaned_ids,
            }
        )

    expected_candidate_ids = [candidate["candidate_id"] for candidate in candidates]
    excluded_candidate_ids = [clean_text(item) for item in excluded_raw]
    expected_order = {candidate_id: index for index, candidate_id in enumerate(expected_candidate_ids)}
    if len(excluded_candidate_ids) != len(set(excluded_candidate_ids)) or any(
        item not in expected_order for item in excluded_candidate_ids
    ):
        raise ValueError(
            "excluded_candidate_ids contains a duplicate or unknown candidate ID"
        )
    if excluded_candidate_ids != sorted(excluded_candidate_ids, key=expected_order.get):
        raise ValueError("Excluded candidate IDs are out of order")
    return points, excluded_candidate_ids


def find_uncovered_candidates(
    points: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    excluded_candidate_ids: list[str],
) -> list[dict[str, Any]]:
    covered_source_ids = {
        sentence_id for point in points for sentence_id in point["source_sentence_ids"]
    }
    excluded_set = set(excluded_candidate_ids)
    return [
        candidate
        for candidate in candidates
        if candidate["candidate_id"] not in excluded_set
        and not set(candidate["source_sentence_ids"]).issubset(covered_source_ids)
    ]


def validate_coverage_repair(
    paper_id: str,
    candidate_id: str,
    target_ids: set[str],
    response: dict[str, Any],
) -> dict[str, str]:
    if response.get("paper_id") != paper_id or response.get("candidate_id") != candidate_id:
        raise ValueError("coverage repair identifiers do not match")
    action = clean_text(response.get("action"))
    target_id = clean_text(response.get("target_id"))
    passage = clean_text(response.get("passage_point"))
    reason = clean_text(response.get("reason"))
    if action == "merge":
        if target_id not in target_ids or not passage or reason:
            raise ValueError("invalid merge coverage repair")
    elif action == "new":
        if target_id or not passage or reason:
            raise ValueError("invalid new coverage repair")
    elif action == "excluded":
        if target_id or passage or reason not in COVERAGE_EXCLUSION_REASONS:
            raise ValueError("invalid excluded coverage repair")
    else:
        raise ValueError("invalid coverage repair action")
    if passage and NON_ENGLISH_RE.search(passage):
        raise ValueError("coverage repair passage is non-English")
    return {
        "candidate_id": candidate_id,
        "action": action,
        "target_id": target_id,
        "passage_point": passage,
        "reason": reason,
    }


def validate_unified_response(
    paper_id: str,
    response: dict[str, Any],
    target_ids: list[str],
    enforce_explicit_names: bool = True,
) -> dict[str, str]:
    if response.get("paper_id") != paper_id or not isinstance(
        response.get("passage_points"), list
    ):
        raise ValueError("unified response structure mismatch")
    values = response["passage_points"]
    output_ids = [clean_text(value.get("target_id")) for value in values]
    if output_ids != target_ids:
        raise ValueError("unified target IDs or order changed")
    unified: dict[str, str] = {}
    for value in values:
        target_id = clean_text(value.get("target_id"))
        passage = conservative_text_compliance(clean_text(value.get("unified_passage_point")))
        if not passage or NON_ENGLISH_RE.search(passage):
            raise ValueError(f"Unified passage is empty or non-English: {target_id}")
        pronoun_match = REFERENTIAL_PRONOUN_RE.search(passage)
        if enforce_explicit_names and pronoun_match:
            raise ValueError(
                f"Unified passage contains forbidden word '{pronoun_match.group(0)}' in "
                f"{target_id}: {passage[:500]}"
            )
        unified[target_id] = passage
    return unified


def validate_pathway_response(
    paper_id: str,
    response: dict[str, Any],
    target_ids: list[str],
) -> dict[str, list[str]]:
    if response.get("paper_id") != paper_id or not isinstance(
        response.get("annotations"), list
    ):
        raise ValueError("pathway response structure mismatch")
    values = response["annotations"]
    output_ids = [clean_text(value.get("target_id")) for value in values]
    if output_ids != target_ids:
        raise ValueError("pathway target IDs or order changed")
    pathways: dict[str, list[str]] = {}
    for value in values:
        target_id = clean_text(value.get("target_id"))
        labels = value.get("pathways")
        if not isinstance(labels, list):
            raise ValueError(f"Pathways must be an array: {target_id}")
        cleaned = [clean_text(label) for label in labels]
        if len(cleaned) != len(set(cleaned)) or any(
            label not in ALLOWED_PATHWAYS for label in cleaned
        ):
            raise ValueError(f"Invalid pathway labels: {target_id}")
        pathways[target_id] = sorted(cleaned, key=ALLOWED_PATHWAYS.index)
    return pathways


def validate_quantitative_response(
    paper_id: str,
    response: dict[str, Any],
    target_ids: list[str],
) -> dict[str, str]:
    normalized = validate_unified_response(
        paper_id, response, target_ids, enforce_explicit_names=False
    )
    normalized = {
        target_id: conservative_text_compliance(passage)
        for target_id, passage in normalized.items()
    }
    violations = {
        target_id: match.group(0)
        for target_id, passage in normalized.items()
        if (match := PROHIBITED_QUANTITATIVE_RE.search(passage))
    }
    if violations:
        raise ValueError(f"Exact quantitative expressions remain: {violations}")
    return normalized


def validate_name_repair_response(
    paper_id: str,
    response: dict[str, Any],
    target_ids: list[str],
) -> dict[str, str]:
    repaired = validate_unified_response(
        paper_id, response, target_ids, enforce_explicit_names=True
    )
    violations = {
        target_id: match.group(0)
        for target_id, passage in repaired.items()
        if (match := PROHIBITED_QUANTITATIVE_RE.search(passage))
    }
    if violations:
        raise ValueError(f"Name repair reintroduced exact values: {violations}")
    return repaired


def validate_final_compliance_response(
    paper_id: str,
    response: dict[str, Any],
    target_ids: list[str],
) -> dict[str, str]:
    repaired = validate_unified_response(
        paper_id, response, target_ids, enforce_explicit_names=False
    )
    repaired = {
        target_id: conservative_text_compliance(passage)
        for target_id, passage in repaired.items()
    }
    quantitative_violations = {
        target_id: match.group(0)
        for target_id, passage in repaired.items()
        if (match := PROHIBITED_QUANTITATIVE_RE.search(passage))
    }
    if quantitative_violations:
        raise ValueError(
            f"Final compliance reintroduced exact values: {quantitative_violations}"
        )
    violations = {
        target_id: passage[:300]
        for target_id, passage in repaired.items()
        if MODEL_TEXT_ERROR_RE.search(passage) or METHOD_NARRATION_RE.search(passage)
    }
    if violations:
        raise ValueError(f"Final text compliance violations remain: {violations}")
    return repaired


def validate_reference_phrase_response(
    paper_id: str,
    target_id: str,
    forbidden_text: str,
    response: dict[str, Any],
) -> str:
    if (
        response.get("paper_id") != paper_id
        or response.get("target_id") != target_id
        or clean_text(response.get("forbidden_text")).lower() != forbidden_text.lower()
    ):
        raise ValueError("reference phrase identifiers do not match")
    replacement = conservative_text_compliance(clean_text(response.get("replacement")))
    if not replacement:
        raise ValueError("reference phrase replacement is empty")
    if REFERENTIAL_PRONOUN_RE.search(replacement):
        raise ValueError(f"replacement contains a forbidden word: {replacement}")
    if PROHIBITED_QUANTITATIVE_RE.search(replacement):
        raise ValueError(f"replacement contains an exact value: {replacement}")
    if NON_ENGLISH_RE.search(replacement) or MODEL_TEXT_ERROR_RE.search(replacement):
        raise ValueError(f"replacement contains invalid text: {replacement}")
    if "\n" in replacement or len(replacement) > 300:
        raise ValueError(f"replacement must be a concise phrase: {replacement}")
    return replacement


def sentence_span_for_match(text: str, start: int, end: int) -> tuple[int, int]:
    left_boundaries = [text.rfind(marker, 0, start) for marker in (". ", "? ", "! ")]
    left = max(left_boundaries) + 2
    right_candidates = [
        position + 1
        for marker in (". ", "? ", "! ")
        if (position := text.find(marker, end)) >= 0
    ]
    right = min(right_candidates) if right_candidates else len(text)
    return left, right


def add_usage(total: Counter[str], result: ApiResult) -> None:
    total["prompt_tokens"] += result.prompt_tokens
    total["completion_tokens"] += result.completion_tokens
    total["cached_prompt_tokens"] += result.cached_prompt_tokens


def materialize_passage_points(
    paper_id: str,
    passage_root: Path,
    passage_points: list[dict[str, Any]],
    force: bool,
) -> None:
    passage_root.mkdir(parents=True, exist_ok=True)
    temporary = passage_root / f".materialize.tmp.{os.getpid()}"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    for point in passage_points:
        point_dir = temporary / point["passage_id"]
        point_dir.mkdir()
        (point_dir / "original_passage_point.txt").write_text(
            point["original_passage_point"] + "\n", encoding="utf-8"
        )
        reference_lines = [
            f"[{record['sentence_id']}]: [{record['source']}] {record['text']}"
            for record in point["references"]
        ]
        (point_dir / "passage_point_references.txt").write_text(
            "\n".join(reference_lines) + ("\n" if reference_lines else ""),
            encoding="utf-8",
        )
        (point_dir / "unified_passage_point.txt").write_text(
            point["unified_passage_point"] + "\n", encoding="utf-8"
        )
        (point_dir / "pathway_assignment.txt").write_text(
            "+".join(point["pathways"]) + ("\n" if point["pathways"] else ""),
            encoding="utf-8",
        )
    expected_point_dirs = {point["passage_id"] for point in passage_points}
    existing_point_dirs = {
        path
        for path in passage_root.iterdir()
        if path.is_dir()
        and re.fullmatch(rf"{re.escape(paper_id)}K\d{{4,}}", path.name)
    }
    unexpected_point_dirs = {
        path.name for path in existing_point_dirs if path.name not in expected_point_dirs
    }
    if unexpected_point_dirs and not force:
        shutil.rmtree(temporary)
        raise FileExistsError(
            f"Unexpected existing passage-point directories for {paper_id}: "
            f"{sorted(unexpected_point_dirs)[:10]}"
        )
    for point_dir in existing_point_dirs:
        shutil.rmtree(point_dir)
    for point_dir in sorted(temporary.iterdir()):
        point_dir.replace(passage_root / point_dir.name)
    shutil.rmtree(temporary)


def existing_reference_is_valid(aggregate_path: Path, passage_root: Path) -> bool:
    if not aggregate_path.is_file() or not passage_root.is_dir():
        return False
    try:
        aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
        points = aggregate.get("passage_points")
        if not isinstance(points, list):
            return False
        expected_dirs = {point["passage_id"] for point in points}
        paper_id = str(aggregate.get("paper_id") or "")
        actual_dirs = {
            path.name
            for path in passage_root.iterdir()
            if path.is_dir()
            and re.fullmatch(rf"{re.escape(paper_id)}K\d{{4,}}", path.name)
        }
        if expected_dirs != actual_dirs:
            return False
        for point_id in expected_dirs:
            point_dir = passage_root / point_id
            for filename in (
                "original_passage_point.txt",
                "passage_point_references.txt",
                "unified_passage_point.txt",
                "pathway_assignment.txt",
            ):
                if not (point_dir / filename).is_file():
                    return False
        return True
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


async def process_paper(
    selection: dict[str, Any],
    args: argparse.Namespace,
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    prompts: dict[str, str],
) -> PaperResult:
    paper_id = str(selection["paper_id"])
    started = time.monotonic()
    paper_dir = args.database_root / "papers" / paper_id
    content_dir = paper_dir / "content"
    if args.output_layout == "paper":
        passage_root = paper_dir / "passage_points"
        aggregate_path = passage_root / "passage_points.json"
        work_path = passage_root / ".point_checkpoint.json"
    else:
        passage_root = content_dir / "passage_points"
        aggregate_path = content_dir / "passage_points.json"
        work_path = content_dir / ".point_checkpoint.json"
    llm_event_log_path = passage_root / ".point_requests.jsonl"
    if existing_reference_is_valid(aggregate_path, passage_root) and not args.force:
        aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
        return PaperResult(
            paper_id=paper_id,
            status="skipped_complete",
            passage_count=len(aggregate["passage_points"]),
            chunk_count=int(aggregate.get("chunk_count") or 0),
            elapsed_seconds=time.monotonic() - started,
        )

    input_path = content_dir / "point_inputs.jsonl"
    records = read_jsonl(input_path)
    validate_source_records(paper_id, records)
    input_sha256 = sha256_path(input_path)
    cache_config = {
        "schema_version": "2.0",
        "model": args.model,
        "chunk_chars": args.chunk_chars,
        "prompt_sha256": {
            key: hashlib.sha256(value.encode("utf-8")).hexdigest()
            for key, value in prompts.items()
        },
    }
    cache_config_sha256 = hashlib.sha256(
        json.dumps(cache_config, sort_keys=True).encode("utf-8")
    ).hexdigest()
    work_path.parent.mkdir(parents=True, exist_ok=True)
    work: dict[str, Any] = {
        "schema_version": "2.0",
        "paper_id": paper_id,
        "input_sha256": input_sha256,
        "config_sha256": cache_config_sha256,
    }
    if work_path.is_file():
        try:
            prior_work = json.loads(work_path.read_text(encoding="utf-8"))
            if (
                prior_work.get("paper_id") == paper_id
                and prior_work.get("input_sha256") == input_sha256
                and prior_work.get("config_sha256") == cache_config_sha256
            ):
                work = prior_work
        except (OSError, ValueError, json.JSONDecodeError):
            pass

    def save_work() -> None:
        write_json(work_path, work)

    record_by_id = {str(record["sentence_id"]): record for record in records}
    all_source_ids = set(record_by_id)
    chunks = make_chunks(records, args.chunk_chars)
    context = paper_context(records)
    usage: Counter[str] = Counter()

    async def extract_chunk(
        index: int,
        chunk: list[dict[str, Any]],
        split_depth: int = 0,
    ) -> list[dict[str, Any]]:
        allowed_ids = {str(record["sentence_id"]) for record in chunk}
        payload = {
            "paper_id": paper_id,
            "chunk_index": index,
            "chunk_count": len(chunks),
            "paper_context": context,
            "evidence_records": [
                {
                    "sentence_id": record["sentence_id"],
                    "source": record["source"],
                    "text": record["text"],
                }
                for record in chunk
            ],
        }
        try:
            result = await call_json(
                client,
                semaphore,
                args.model,
                "Extract only evidence-grounded maize biology and return one valid JSON object.",
                prompts["extract"],
                payload,
                "extract",
                args.max_tokens,
                args.max_retries,
                args.request_deadline,
                validator=lambda value: validate_candidate_response(
                    paper_id,
                    index,
                    value,
                    allowed_ids,
                    salvage=True,
                ),
                event_log_path=llm_event_log_path,
            )
        except RuntimeError as exc:
            if (
                should_split_extract_error(exc)
                and len(chunk) > 1
                and split_depth < EXTRACT_MAX_SPLIT_DEPTH
            ):
                midpoint = max(1, len(chunk) // 2)
                append_jsonl(
                    llm_event_log_path,
                    {
                        "logged_at_utc": datetime.now(timezone.utc).isoformat(),
                        "stage": "extract-split",
                        "chunk_index": index,
                        "split_depth": split_depth,
                        "left_records": midpoint,
                        "right_records": len(chunk) - midpoint,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                split_results = await asyncio.gather(
                    extract_chunk(index * 100 + 1, chunk[:midpoint], split_depth + 1),
                    extract_chunk(index * 100 + 2, chunk[midpoint:], split_depth + 1),
                )
                return [candidate for values in split_results for candidate in values]
            raise
        add_usage(usage, result)
        candidates = validate_candidate_response(
            paper_id,
            index,
            result.payload,
            allowed_ids,
            salvage=True,
        )
        for candidate_index, candidate in enumerate(candidates, start=1):
            candidate["candidate_id"] = f"C{index:03d}-{candidate_index:04d}"
        return candidates

    cached_candidates = work.get("candidates")
    if isinstance(cached_candidates, list) and int(work.get("chunk_count") or 0) == len(chunks):
        candidates = cached_candidates
    else:
        chunk_results = await asyncio.gather(
            *(extract_chunk(index, chunk) for index, chunk in enumerate(chunks, start=1))
        )
        candidates = [candidate for values in chunk_results for candidate in values]
        work["chunk_count"] = len(chunks)
        work["candidates"] = candidates
        save_work()
    if not candidates:
        points: list[dict[str, Any]] = []
        excluded_candidate_ids: list[str] = []
        unified: dict[str, str] = {}
        pathways: dict[str, list[str]] = {}
    else:
        if isinstance(work.get("points"), list) and isinstance(
            work.get("excluded_candidate_ids"), list
        ):
            points = work["points"]
            excluded_candidate_ids = work["excluded_candidate_ids"]
        elif should_use_candidate_merge_fallback(candidates):
            points, excluded_candidate_ids = candidate_merge_fallback_points(candidates)
            work["points"] = points
            work["excluded_candidate_ids"] = excluded_candidate_ids
            work["merge_strategy"] = "candidate_fallback_large_candidate_set"
            save_work()
        else:
            merge_payload = {
                "paper_id": paper_id,
                "paper_context": context,
                "candidate_points": candidates,
            }
            merge_result = await call_json(
                client,
                semaphore,
                args.model,
                "Consolidate maize biology evidence without adding facts. Return one valid JSON object.",
                prompts["merge"],
                merge_payload,
                "merge",
                args.max_tokens,
                args.max_retries,
                args.request_deadline,
                validator=lambda value: validate_merge_response(
                    paper_id, value, candidates, all_source_ids
                ),
                event_log_path=llm_event_log_path,
            )
            add_usage(usage, merge_result)
            points, excluded_candidate_ids = validate_merge_response(
                paper_id, merge_result.payload, candidates, all_source_ids
            )
            work["points"] = points
            work["excluded_candidate_ids"] = excluded_candidate_ids
            save_work()
        source_order = {
            str(record["sentence_id"]): index for index, record in enumerate(records)
        }
        coverage_repaired = False
        while True:
            uncovered = find_uncovered_candidates(
                points, candidates, excluded_candidate_ids
            )
            if not uncovered:
                break
            candidate = uncovered[0]
            existing_target_ids = {point["target_id"] for point in points}
            coverage_payload = {
                "paper_id": paper_id,
                "uncovered_candidate": candidate,
                "passage_points": [
                    {
                        "target_id": point["target_id"],
                        "original_passage_point": point["original_passage_point"],
                        "source_sentence_ids": point["source_sentence_ids"],
                    }
                    for point in points
                ],
            }
            coverage_result = await call_json(
                client,
                semaphore,
                args.model,
                "Repair one missing evidence assignment without losing biology. Return one valid JSON object.",
                prompts["repair_coverage"],
                coverage_payload,
                "repair-coverage",
                args.max_tokens,
                args.max_retries,
                args.request_deadline,
                validator=lambda value, candidate_id=candidate["candidate_id"], ids=existing_target_ids: validate_coverage_repair(
                    paper_id, candidate_id, ids, value
                ),
                event_log_path=llm_event_log_path,
            )
            add_usage(usage, coverage_result)
            repair = validate_coverage_repair(
                paper_id,
                candidate["candidate_id"],
                existing_target_ids,
                coverage_result.payload,
            )
            if repair["action"] == "merge":
                target = next(
                    point for point in points if point["target_id"] == repair["target_id"]
                )
                target["original_passage_point"] = repair["passage_point"]
                target["source_sentence_ids"] = sorted(
                    set(target["source_sentence_ids"])
                    | set(candidate["source_sentence_ids"]),
                    key=source_order.get,
                )
            elif repair["action"] == "new":
                points.append(
                    {
                        "target_id": f"K{len(points) + 1:04d}",
                        "original_passage_point": repair["passage_point"],
                        "source_sentence_ids": sorted(
                            set(candidate["source_sentence_ids"]), key=source_order.get
                        ),
                    }
                )
            else:
                excluded_candidate_ids.append(candidate["candidate_id"])
                candidate_order = {
                    item["candidate_id"]: index for index, item in enumerate(candidates)
                }
                excluded_candidate_ids.sort(key=candidate_order.get)
            coverage_repaired = True
            work["points"] = points
            work["excluded_candidate_ids"] = excluded_candidate_ids
            save_work()
        if coverage_repaired:
            work.pop("unified", None)
            work.pop("pathways", None)
            save_work()
        quantitative_original_batches = [
            [
                point
                for point in points[index : index + args.quantitative_batch_size]
                if PROHIBITED_QUANTITATIVE_RE.search(point["original_passage_point"])
            ]
            for index in range(0, len(points), args.quantitative_batch_size)
        ]
        quantitative_original_batches = [
            batch for batch in quantitative_original_batches if batch
        ]
        for point_batch in quantitative_original_batches:
            batch_target_ids = [point["target_id"] for point in point_batch]
            quantitative_payload = {
                "paper_id": paper_id,
                "passage_points": [
                    {
                        "target_id": point["target_id"],
                        "unified_passage_point": point["original_passage_point"],
                    }
                    for point in point_batch
                ],
            }
            quantitative_result = await call_json(
                client,
                semaphore,
                args.model,
                "Convert exact experimental values to qualitative biological relationships. Return one valid JSON object.",
                prompts["normalize_quantitative"],
                quantitative_payload,
                "normalize-quantitative-original",
                args.max_tokens,
                args.max_retries,
                args.request_deadline,
                validator=lambda value, ids=batch_target_ids: validate_quantitative_response(
                    paper_id, value, ids
                ),
                temperature=0.3,
                event_log_path=llm_event_log_path,
            )
            add_usage(usage, quantitative_result)
            normalized_originals = validate_quantitative_response(
                paper_id, quantitative_result.payload, batch_target_ids
            )
            for point in point_batch:
                point["original_passage_point"] = normalized_originals[point["target_id"]]
            work["points"] = points
            work.pop("unified", None)
            work.pop("pathways", None)
            save_work()
        target_ids = [point["target_id"] for point in points]
        unified = work.get("unified") if isinstance(work.get("unified"), dict) else {}
        pathways = work.get("pathways") if isinstance(work.get("pathways"), dict) else {}
        point_batches = [
            [point for point in points[index : index + args.postprocess_batch_size] if point["target_id"] not in unified]
            for index in range(0, len(points), args.postprocess_batch_size)
        ]
        point_batches = [batch for batch in point_batches if batch]
        for point_batch in point_batches:
            batch_target_ids = [point["target_id"] for point in point_batch]
            unify_payload = {
                "paper_id": paper_id,
                "passage_points": [
                    {
                        **point,
                        "reference_records": [
                            {
                                "sentence_id": sentence_id,
                                "source": record_by_id[sentence_id]["source"],
                                "text": record_by_id[sentence_id]["text"],
                            }
                            for sentence_id in point["source_sentence_ids"]
                        ],
                    }
                    for point in point_batch
                ],
            }
            unify_result = await call_json(
                client,
                semaphore,
                args.model,
                "Resolve source-supported entity names and return one valid JSON object.",
                prompts["unify"],
                unify_payload,
                "unify",
                args.max_tokens,
                args.max_retries,
                args.request_deadline,
                validator=lambda value, ids=batch_target_ids: validate_unified_response(
                    paper_id, value, ids, enforce_explicit_names=False
                ),
                event_log_path=llm_event_log_path,
            )
            add_usage(usage, unify_result)
            unified.update(
                validate_unified_response(
                    paper_id,
                    unify_result.payload,
                    batch_target_ids,
                    enforce_explicit_names=False,
                )
            )
            work["unified"] = unified
            save_work()

        quantitative_unified_batches = [
            [
                point
                for point in points[index : index + args.quantitative_batch_size]
                if PROHIBITED_QUANTITATIVE_RE.search(unified[point["target_id"]])
            ]
            for index in range(0, len(points), args.quantitative_batch_size)
        ]
        quantitative_unified_batches = [
            batch for batch in quantitative_unified_batches if batch
        ]
        for point_batch in quantitative_unified_batches:
            batch_target_ids = [point["target_id"] for point in point_batch]
            quantitative_payload = {
                "paper_id": paper_id,
                "passage_points": [
                    {
                        "target_id": point["target_id"],
                        "unified_passage_point": unified[point["target_id"]],
                    }
                    for point in point_batch
                ],
            }
            quantitative_result = await call_json(
                client,
                semaphore,
                args.model,
                "Convert exact experimental values to qualitative biological relationships. Return one valid JSON object.",
                prompts["normalize_quantitative"],
                quantitative_payload,
                "normalize-quantitative-unified",
                args.max_tokens,
                args.max_retries,
                args.request_deadline,
                validator=lambda value, ids=batch_target_ids: validate_quantitative_response(
                    paper_id, value, ids
                ),
                temperature=0.3,
                event_log_path=llm_event_log_path,
            )
            add_usage(usage, quantitative_result)
            unified.update(
                validate_quantitative_response(
                    paper_id, quantitative_result.payload, batch_target_ids
                )
            )
            for target_id in batch_target_ids:
                unified[target_id] = conservative_text_compliance(unified[target_id])
            work["unified"] = unified
            work.pop("pathways", None)
            save_work()

        def needs_name_repair(point: dict[str, Any]) -> bool:
            passage = unified[point["target_id"]]
            return bool(
                REFERENTIAL_PRONOUN_RE.search(passage)
                or VAGUE_ENTITY_RE.search(passage)
            )

        for name_repair_round in range(2):
            name_repair_points = [point for point in points if needs_name_repair(point)]
            if not name_repair_points:
                break
            for index in range(0, len(name_repair_points), args.name_repair_batch_size):
                point_batch = name_repair_points[index : index + args.name_repair_batch_size]
                batch_target_ids = [point["target_id"] for point in point_batch]
                name_repair_payload = {
                    "paper_id": paper_id,
                    "passage_points": [
                        {
                            "target_id": point["target_id"],
                            "unified_passage_point": unified[point["target_id"]],
                            "reference_records": [
                                {
                                    "sentence_id": sentence_id,
                                    "source": record_by_id[sentence_id]["source"],
                                    "text": record_by_id[sentence_id]["text"],
                                }
                                for sentence_id in point["source_sentence_ids"]
                            ],
                        }
                        for point in point_batch
                    ],
                }
                try:
                    name_repair_result = await call_json(
                        client,
                        semaphore,
                        args.model,
                        "Replace referential wording with precise source-supported names. Return one valid JSON object.",
                        prompts["repair_names"],
                        name_repair_payload,
                        f"repair-names-round-{name_repair_round + 1}",
                        args.max_tokens,
                        args.max_retries,
                        args.request_deadline,
                        validator=lambda value, ids=batch_target_ids: validate_name_repair_response(
                            paper_id, value, ids
                        ),
                        temperature=0.2,
                        event_log_path=llm_event_log_path,
                    )
                except Exception as exc:  # noqa: BLE001
                    work.setdefault("name_repair_failures", []).append(
                        {
                            "target_ids": batch_target_ids,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    save_work()
                    continue
                add_usage(usage, name_repair_result)
                repaired = validate_name_repair_response(
                    paper_id, name_repair_result.payload, batch_target_ids
                )
                for target_id, passage in repaired.items():
                    unified[target_id] = conservative_text_compliance(passage)
                work["unified"] = unified
                work.pop("pathways", None)
                save_work()

        async def resolve_referential_words() -> None:
            for point in points:
                target_id = point["target_id"]
                repair_count = 0
                while (pronoun_match := REFERENTIAL_PRONOUN_RE.search(unified[target_id])):
                    repair_count += 1
                    if repair_count > 50:
                        raise ValueError(f"Too many name repairs required for {target_id}")
                    passage = unified[target_id]
                    sentence_start, sentence_end = sentence_span_for_match(
                        passage, pronoun_match.start(), pronoun_match.end()
                    )
                    sentence = passage[sentence_start:sentence_end]
                    forbidden_text = pronoun_match.group(0)
                    phrase_payload = {
                        "paper_id": paper_id,
                        "target_id": target_id,
                        "forbidden_text": forbidden_text,
                        "sentence": sentence,
                        "preceding_context": passage[
                            max(0, sentence_start - 1000) : sentence_start
                        ].strip(),
                        "following_context": passage[
                            sentence_end : min(len(passage), sentence_end + 500)
                        ].strip(),
                        "reference_records": [
                            {
                                "sentence_id": sentence_id,
                                "source": record_by_id[sentence_id]["source"],
                                "text": record_by_id[sentence_id]["text"],
                            }
                            for sentence_id in point["source_sentence_ids"]
                        ],
                    }
                    phrase_result = await call_json(
                        client,
                        semaphore,
                        args.model,
                        "Return only a precise replacement phrase for one forbidden referential word.",
                        prompts["resolve_reference"],
                        phrase_payload,
                        "resolve-reference-phrase",
                        2048,
                        args.max_retries,
                        args.request_deadline,
                        validator=lambda value, target=target_id, forbidden=forbidden_text: validate_reference_phrase_response(
                            paper_id, target, forbidden, value
                        ),
                        temperature=0.5,
                        event_log_path=llm_event_log_path,
                    )
                    add_usage(usage, phrase_result)
                    replacement = validate_reference_phrase_response(
                        paper_id,
                        target_id,
                        forbidden_text,
                        phrase_result.payload,
                    )
                    unified[target_id] = (
                        passage[: pronoun_match.start()]
                        + replacement
                        + passage[pronoun_match.end() :]
                    )
                    unified[target_id] = conservative_text_compliance(unified[target_id])
                    work["unified"] = unified
                    work.pop("pathways", None)
                    save_work()

        await resolve_referential_words()

        for target_id in list(unified):
            unified[target_id] = conservative_text_compliance(unified[target_id])
        work["unified"] = unified
        save_work()

        compliance_batches = [
            [
                point
                for point in points[index : index + args.compliance_batch_size]
                if PROHIBITED_QUANTITATIVE_RE.search(unified[point["target_id"]])
                or MODEL_TEXT_ERROR_RE.search(unified[point["target_id"]])
                or METHOD_NARRATION_RE.search(unified[point["target_id"]])
            ]
            for index in range(0, len(points), args.compliance_batch_size)
        ]
        compliance_batches = [batch for batch in compliance_batches if batch]
        for point_batch in compliance_batches:
            batch_target_ids = [point["target_id"] for point in point_batch]
            compliance_payload = {
                "paper_id": paper_id,
                "passage_points": [
                    {
                        "target_id": point["target_id"],
                        "unified_passage_point": unified[point["target_id"]],
                    }
                    for point in point_batch
                ],
            }
            compliance_result = await call_json(
                client,
                semaphore,
                args.model,
                "Proofread the supplied biological passages and satisfy every hard compliance rule. Return one valid JSON object.",
                prompts["final_compliance"],
                compliance_payload,
                "final-compliance",
                args.max_tokens,
                args.max_retries,
                args.request_deadline,
                validator=lambda value, ids=batch_target_ids: validate_final_compliance_response(
                    paper_id, value, ids
                ),
                event_log_path=llm_event_log_path,
            )
            add_usage(usage, compliance_result)
            unified.update(
                validate_final_compliance_response(
                    paper_id, compliance_result.payload, batch_target_ids
                )
            )
            work["unified"] = unified
            work.pop("pathways", None)
            save_work()

        await resolve_referential_words()

        pathway_batches = [
            [point for point in points[index : index + args.postprocess_batch_size] if point["target_id"] not in pathways]
            for index in range(0, len(points), args.postprocess_batch_size)
        ]
        pathway_batches = [batch for batch in pathway_batches if batch]
        for point_batch in pathway_batches:
            batch_target_ids = [point["target_id"] for point in point_batch]
            pathway_payload = {
                "paper_id": paper_id,
                "passage_points": [
                    {
                        "target_id": point["target_id"],
                        "unified_passage_point": unified[point["target_id"]],
                        "reference_records": [
                            {
                                "sentence_id": sentence_id,
                                "source": record_by_id[sentence_id]["source"],
                                "text": record_by_id[sentence_id]["text"],
                            }
                            for sentence_id in point["source_sentence_ids"]
                        ],
                    }
                    for point in point_batch
                ],
            }
            pathway_result = await call_json(
                client,
                semaphore,
                args.model,
                "Assign only directly supported fixed pathway labels. Return one valid JSON object.",
                prompts["pathways"],
                pathway_payload,
                "pathways",
                args.max_tokens,
                args.max_retries,
                args.request_deadline,
                validator=lambda value, ids=batch_target_ids: validate_pathway_response(
                    paper_id, value, ids
                ),
                event_log_path=llm_event_log_path,
            )
            add_usage(usage, pathway_result)
            pathways.update(
                validate_pathway_response(paper_id, pathway_result.payload, batch_target_ids)
            )
            work["pathways"] = pathways
            save_work()

    final_points: list[dict[str, Any]] = []
    for point in points:
        target_id = point["target_id"]
        final_points.append(
            {
                "passage_id": f"{paper_id}{target_id}",
                "original_passage_point": point["original_passage_point"],
                "unified_passage_point": unified[target_id],
                "source_sentence_ids": point["source_sentence_ids"],
                "references": [
                    {
                        "sentence_id": sentence_id,
                        "source": record_by_id[sentence_id]["source"],
                        "text": record_by_id[sentence_id]["text"],
                    }
                    for sentence_id in point["source_sentence_ids"]
                ],
                "pathways": pathways[target_id],
            }
        )

    quality_flags = {
        "referential_pronoun_matches": sum(
            len(REFERENTIAL_PRONOUN_RE.findall(point["unified_passage_point"]))
            for point in final_points
        ),
        "vague_entity_matches": sum(
            len(VAGUE_ENTITY_RE.findall(point["unified_passage_point"]))
            for point in final_points
        ),
        "numeric_expression_matches": sum(
            len(NUMBER_RE.findall(point["unified_passage_point"])) for point in final_points
        ),
        "prohibited_quantitative_matches": sum(
            1
            for point in final_points
            if PROHIBITED_QUANTITATIVE_RE.search(point["original_passage_point"])
            or PROHIBITED_QUANTITATIVE_RE.search(point["unified_passage_point"])
        ),
        "non_english_matches": sum(
            1 for point in final_points if NON_ENGLISH_RE.search(point["unified_passage_point"])
        ),
        "model_text_error_matches": sum(
            1
            for point in final_points
            if MODEL_TEXT_ERROR_RE.search(point["unified_passage_point"])
        ),
        "method_narration_matches": sum(
            1
            for point in final_points
            if METHOD_NARRATION_RE.search(point["unified_passage_point"])
        ),
    }
    if (
        quality_flags["referential_pronoun_matches"]
        or quality_flags["non_english_matches"]
        or quality_flags["prohibited_quantitative_matches"]
        or quality_flags["model_text_error_matches"]
        or quality_flags["method_narration_matches"]
    ):
        work["final_quality_flags"] = quality_flags
        work["final_quality_failed_points"] = [
            point
            for point in final_points
            if REFERENTIAL_PRONOUN_RE.search(point["unified_passage_point"])
            or NON_ENGLISH_RE.search(point["unified_passage_point"])
            or PROHIBITED_QUANTITATIVE_RE.search(point["original_passage_point"])
            or PROHIBITED_QUANTITATIVE_RE.search(point["unified_passage_point"])
            or MODEL_TEXT_ERROR_RE.search(point["unified_passage_point"])
            or METHOD_NARRATION_RE.search(point["unified_passage_point"])
        ]
        save_work()
        raise ValueError(f"Final quality gate failed: {quality_flags}")

    aggregate = {
        "schema_version": "1.0",
        "paper_id": paper_id,
        "status": "machine_generated_candidate_requires_human_validation",
        "model": args.model,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": "point_inputs.jsonl",
        "input_sha256": input_sha256,
        "chunk_count": len(chunks),
        "candidate_count": len(candidates),
        "excluded_candidate_ids": excluded_candidate_ids,
        "passage_points": final_points,
        "allowed_pathways": list(ALLOWED_PATHWAYS),
        "source_specification_declared_pathway_count": len(ALLOWED_PATHWAYS),
        "source_specification_enumerated_pathway_count": len(ALLOWED_PATHWAYS),
        "source_specification_note": (
            "The project specification text says eight pathway choices but enumerates "
            "seven labels; this run uses the enumerated fixed labels only."
        ),
        "quality_flags": quality_flags,
        "usage": dict(usage),
        "prompt_files": {key: str(getattr(args, f"prompt_{key}")) for key in prompts},
    }
    materialize_passage_points(paper_id, passage_root, final_points, args.force)
    write_json(aggregate_path, aggregate)
    work_path.unlink(missing_ok=True)
    llm_event_log_path.unlink(missing_ok=True)
    return PaperResult(
        paper_id=paper_id,
        status="completed",
        passage_count=len(final_points),
        chunk_count=len(chunks),
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        cached_prompt_tokens=usage["cached_prompt_tokens"],
        elapsed_seconds=time.monotonic() - started,
    )


def select_papers(args: argparse.Namespace) -> list[dict[str, Any]]:
    selection_path = args.selection_file or (args.database_root / "selected_papers.jsonl")
    selection = read_jsonl(selection_path)
    if args.paper_id:
        requested = set(args.paper_id)
        selection = [record for record in selection if record.get("paper_id") in requested]
        found = {record["paper_id"] for record in selection}
        missing = sorted(requested - found)
        if missing:
            raise SystemExit(f"Requested paper IDs are not in the selected split: {missing}")
    if args.limit is not None:
        if args.limit <= 0:
            raise SystemExit("limit must be positive")
        selection = selection[: args.limit]
    return selection


async def run(args: argparse.Namespace) -> int:
    global REQUEST_POOL_SEMAPHORE
    api_key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip().lstrip("\ufeff")
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set")
    for name in (
        "chunk_chars",
        "concurrency",
        "request_pool_size",
        "paper_concurrency",
        "max_retries",
        "max_tokens",
        "postprocess_batch_size",
        "name_repair_batch_size",
        "quantitative_batch_size",
        "compliance_batch_size",
        "progress_every",
    ):
        if name == "request_pool_size" and int(getattr(args, name)) == 0:
            continue
        if int(getattr(args, name)) <= 0:
            raise SystemExit(f"{name} must be positive")
    REQUEST_POOL_SEMAPHORE = (
        asyncio.Semaphore(args.request_pool_size)
        if args.request_pool_size
        else None
    )

    prompts = {
        "extract": args.prompt_extract.read_text(encoding="utf-8"),
        "merge": args.prompt_merge.read_text(encoding="utf-8"),
        "unify": args.prompt_unify.read_text(encoding="utf-8"),
        "pathways": args.prompt_pathways.read_text(encoding="utf-8"),
        "repair_names": args.prompt_repair_names.read_text(encoding="utf-8"),
        "repair_coverage": args.prompt_repair_coverage.read_text(encoding="utf-8"),
        "normalize_quantitative": args.prompt_normalize_quantitative.read_text(
            encoding="utf-8"
        ),
        "final_compliance": args.prompt_final_compliance.read_text(encoding="utf-8"),
        "resolve_reference": args.prompt_resolve_reference.read_text(encoding="utf-8"),
    }
    for prompt_name in ("extract", "merge", "repair_coverage", "final_compliance"):
        if "Additional cited-claim evidence rule:" not in prompts[prompt_name]:
            prompts[prompt_name] = (
                prompts[prompt_name].rstrip() + "\n\n" + CITED_CLAIM_INVARIANT + "\n"
            )
    selection = select_papers(args)
    if not selection:
        raise SystemExit("No papers selected")
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        timeout=args.timeout,
        max_retries=0,
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    for record in selection:
        queue.put_nowait(record)
    results: list[PaperResult] = []
    result_lock = asyncio.Lock()
    failure_log_lock = asyncio.Lock()
    started = time.monotonic()

    def infer_work_path(paper_id: str) -> Path:
        paper_dir = args.database_root / "papers" / paper_id
        if args.output_layout == "paper":
            return paper_dir / "passage_points" / ".point_checkpoint.json"
        return paper_dir / "content" / ".point_checkpoint.json"

    async def append_failure_log(result: PaperResult) -> None:
        if not args.failure_log:
            return
        work_path = infer_work_path(result.paper_id)
        work_keys: list[str] = []
        if work_path.is_file():
            try:
                work_value = json.loads(work_path.read_text(encoding="utf-8"))
                if isinstance(work_value, dict):
                    work_keys = sorted(str(key) for key in work_value)
            except (OSError, ValueError, json.JSONDecodeError):
                work_keys = ["unreadable_work_cache"]
        record = {
            "logged_at_utc": datetime.now(timezone.utc).isoformat(),
            "paper_id": result.paper_id,
            "status": result.status,
            "error": result.error,
            "work_cache": str(work_path),
            "work_keys": work_keys,
        }
        async with failure_log_lock:
            args.failure_log.parent.mkdir(parents=True, exist_ok=True)
            with args.failure_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    async def worker() -> None:
        while True:
            try:
                record = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            paper_id = str(record["paper_id"])
            try:
                result = await process_paper(
                    record, args, client, semaphore, prompts
                )
            except Exception as exc:  # noqa: BLE001
                result = PaperResult(
                    paper_id=paper_id,
                    status="failed",
                    elapsed_seconds=0.0,
                    error=f"{type(exc).__name__}: {exc}",
                )
                await append_failure_log(result)
            finally:
                queue.task_done()
            async with result_lock:
                results.append(result)
                completed = len(results)
                if completed == 1 or completed % args.progress_every == 0 or completed == len(selection):
                    failures = sum(item.status == "failed" for item in results)
                    print(
                        f"completed={completed}/{len(selection)} failures={failures} "
                        f"paper_id={paper_id} status={result.status}",
                        flush=True,
                    )

    workers = [
        asyncio.create_task(worker())
        for _ in range(min(args.paper_concurrency, len(selection)))
    ]
    await asyncio.gather(*workers)
    results.sort(key=lambda item: next(
        index for index, record in enumerate(selection) if record["paper_id"] == item.paper_id
    ))
    summary = {
        "schema_version": "1.0",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "selected_paper_count": len(selection),
        "completed_paper_count": sum(item.status == "completed" for item in results),
        "skipped_complete_paper_count": sum(
            item.status == "skipped_complete" for item in results
        ),
        "failed_paper_count": sum(item.status == "failed" for item in results),
        "passage_point_count": sum(item.passage_count for item in results),
        "prompt_tokens": sum(item.prompt_tokens for item in results),
        "completion_tokens": sum(item.completion_tokens for item in results),
        "cached_prompt_tokens": sum(item.cached_prompt_tokens for item in results),
        "elapsed_seconds": time.monotonic() - started,
        "results": [item.__dict__ for item in results],
    }
    summary_name = (
        "point_extraction_summary.json"
        if args.limit is None and not args.paper_id
        else "point_subset_summary.json"
    )
    summary_output = args.summary_output or (args.database_root / summary_name)
    write_json(summary_output, summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}, sort_keys=True))
    return 1 if summary["failed_paper_count"] else 0


def main() -> int:
    return asyncio.run(run(parse_args()))


if __name__ == "__main__":
    sys.exit(main())
