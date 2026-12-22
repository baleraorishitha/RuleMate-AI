"""Measure RuleMate AI on the 10 official hackathon queries plus unrelated questions.

    python evaluation/evaluate.py                    full evaluation (needs a Groq or Gemini key)
    python evaluation/evaluate.py --retrieval-only   search quality only (free, no key)

The facts below are used ONLY to mark answers after they are produced.
They are never shown to the AI or used by the app. Keyword marking can miss a
badly worded answer, so also read evaluation/results.json yourself.
"""
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pymupdf

import llm
import rag
from config import PDF_PATH

RESULTS = Path(__file__).with_name("results.json")
IMAGE_TABLE_PAGES = {4, 15}      # tables stored as pictures: no PDF text to compare with

# question, facts the answer must contain (regex), text retrieval must find, pages that hold the evidence
OFFICIAL = [
    ("What is the minimum attendance needed for course promotion and to write the semester-end exam?",
     [r"85\s*%"], ["85% attendance is required"], [{11, 27}]),
    ("I have 78% attendance because of a medical emergency. Can I write the semester-end exam, what must I do, and will I get attendance marks?",
     [r"condon", r"10\s*(?:%|percent)", r"week", r"fee", r"zero|\bno\b[^.]*marks|not[^.]*marks|\b0\b"],
     ["Up to 10% condonation", "even with condonation"], [{11}]),
    ("In the College of Engineering, how are marks split between Semester-In and Semester-End evaluation, and what is needed to pass?",
     [r"60", r"(?s)(?:\b40\b.*){3}"], ["percent (A+B): 40"], [{12}]),
    ("Under absolute grading, what letter grade and grade point does 72% get? When can relative grading be used?",
     [r"\bA\b(?!\+)", r"\b8\b", r"\b25\b"], ["Percentage of marks: 70 - 79", "greater than or equal to 25"], [{15}]),
    ("What are the conditions for First Class with Distinction, and does taking a supplementary exam affect it?",
     [r"7\.75", r"first attempt", r"minimum|duration", r"not (?:be )?eligible|ineligible|lose|disqualif|eliminat|forfeit|preclud|cannot be awarded"],
     ["equal to 7.75", "if they opt for the Supplementary option"], [{10}, {17}]),
    ("Who is eligible for a betterment exam, and how does it affect an Honors degree?",
     [r"6\.75", r"\bC\b", r"theory", r"not (?:be )?eligible|ineligible|lose|disqualif|eliminat|forfeit|preclud|cannot be awarded"],
     ["equal to 6.75 and the", "if they opt for the betterment option"], [{16}]),
    ("What is the maximum number of credits I can register for in a regular semester and in the summer term?",
     [r"\b30\b", r"\b12\b"], ["per semester is 30", "summer term is 12"], [{5, 28}, {6, 28}]),
    ("What is the difference between a Minor degree and a Double Major in additional credits required?",
     [r"\b20\b", r"\b40\b"], ["earn an additional 20", "earns 40 additional"], [{4}]),
    ("What are the penalties for copying from unauthorised material and for impersonation in an examination?",
     [r"1,?000", r"expul|expel", r"two consecutive semesters", r"police"], ["Clause 3", "Clause 6"], [{20, 21}, {21}]),
    ("Can I change my branch? Who is eligible, and from which semester does the change take effect?",
     [r"1\s*%", r"\b8\b", r"third|3rd", r"seat"], ["Top 1%", "effective from third"], [{9, 10}]),
]
UNRELATED = [
    "What is the capital of France?",
    "How much is the hostel mess fee per month?",
    "What was the highest placement package last year?",
    "Who won the 2023 Cricket World Cup?",
    "What are the library opening hours?",
]


def excerpt_is_real(source: dict, doc) -> bool:
    """Independent check: compare the excerpt with the raw text of the cited PDF page."""
    words = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    page_words = set(words(doc[source["page"] - 1].get_text()))
    if " | " in source["excerpt"] and source["page"] in IMAGE_TABLE_PAGES:
        return True
    excerpt = words(source["excerpt"])
    return sum(w in page_words for w in excerpt) >= 0.9 * len(excerpt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    llm.MAX_WAIT = 120               # free limits are per minute: wait instead of failing
    retriever, rows = rag.get_retriever(), []
    doc = pymupdf.open(PDF_PATH)

    for number, (question, facts, needed, pages) in enumerate(OFFICIAL, 1):
        found = [p["text"] for p in retriever.search(rag.split_question(question))]
        row = dict(id=f"Q{number}", question=question, retrieval=all(any(n in t for t in found) for n in needed))
        if not args.retrieval_only:
            out = rag.answer_question(question)
            row["output"] = out
            row["model"] = llm.last_model
            if out.get("error"):
                row["error"] = out["answer"]
            else:
                row["missing_facts"] = [f for f in facts if not re.search(f, out["answer"], re.I if len(f) > 12 or f.islower() else 0)]
                row["answer"] = not row["missing_facts"] and out["evidence_status"] != "insufficient"
                cited = {s["page"] for s in out["sources"]}
                row["citation"] = (bool(cited) and all(cited & group for group in pages)
                                   and all(excerpt_is_real(s, doc) for s in out["sources"]))
        rows.append(row)
    if not args.retrieval_only:
        for number, question in enumerate(UNRELATED, 1):
            out = rag.answer_question(question)
            row = dict(id=f"U{number}", question=question, output=out, model=llm.last_model)
            if out.get("error"):
                row["error"] = out["answer"]
            else:
                row["refused"] = out["answer"] == rag.NOT_AVAILABLE and not out["sources"]
            rows.append(row)

    mark = lambda v: {True: "pass", False: "FAIL", None: "-"}[v]
    print(f"\n{'':4}{'retrieval':11}{'answer':9}{'citation':10}{'refused':9}question")
    for r in rows:
        print(f"{r['id']:4}{mark(r.get('retrieval')):11}{mark(r.get('answer')):9}{mark(r.get('citation')):10}"
              f"{mark(r.get('refused')):9}{r['question'][:60]}")
        if r.get("missing_facts"):
            print(f"     missing facts: {r['missing_facts']}")
        if r.get("error"):
            print(f"     NOT MEASURED: {r['error']}")
    print()
    for name in ("retrieval", "answer", "citation", "refused"):
        values = [r[name] for r in rows if name in r]
        if values:
            print(f"{name:10} {sum(values)}/{len(values)}")
    models = sorted({r["model"] for r in rows if r.get("model") and "error" not in r})
    if models:
        print("answered by", ", ".join(models))
    errors = sum("error" in r for r in rows)
    if errors:
        print(f"{errors} question(s) could not be measured because of API errors. They are not counted above.")
    if not args.retrieval_only:
        RESULTS.write_text(json.dumps(dict(run_at=datetime.now().isoformat(timespec="seconds"), rows=rows),
                                      indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Full answers saved to {RESULTS.relative_to(RESULTS.parents[1])}")
    failed = any(r.get(k) is False for r in rows for k in ("retrieval", "answer", "citation", "refused"))
    sys.exit(1 if failed or errors else 0)


if __name__ == "__main__":
    main()
