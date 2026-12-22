"""Checks that the PDF is read correctly. No internet or API key needed."""
import pymupdf
import pytest

import ingest
from config import PDF_PATH


@pytest.fixture(scope="module")
def chunks():
    with pymupdf.open(PDF_PATH) as doc:
        return ingest.build_chunks(doc)


def find(chunks, text):
    return [c for c in chunks if text in c["text"]]


def test_every_page_is_covered(chunks):
    assert {page for c in chunks for page, _ in c["parts"]} == set(range(1, 29))


def test_no_words_are_lost(chunks):
    """At least 99% of the words printed on each page must reach a chunk."""
    import re
    words = lambda s: set(re.findall(r"[a-z]{4,}", s.lower()))
    indexed = words(" ".join(c["section"] + " " + c["text"] for c in chunks))
    with pymupdf.open(PDF_PATH) as doc:
        for number, page in enumerate(doc, 1):
            printed = words(page.get_text().replace("-\n", "-"))
            missing = printed - indexed - {"koneru", "lakshmaiah", "education", "foundation"}
            assert len(missing) <= 0.01 * len(printed) + 1, (number, missing)


def test_image_grading_table_is_read(chunks):
    chunk = find(chunks, "Percentage of marks")[0]
    assert "Performance: Very Good | Letter Grade: A | Grade Point: 8 | Percentage of marks: 70 - 79" in chunk["text"]
    assert "Letter Grade: O | Grade Point: 10" in chunk["text"]
    assert chunk["page_start"] == 15 and "Absolute Grading" in chunk["section"]


def test_pass_mark_table_is_read(chunks):
    text = find(chunks, "College of Engineering | Semester-In")[0]["text"]
    assert "(A): 60" in text and "(B): 40" in text and "(A+B): 40" in text and "percent B: 40" in text


def test_rule_split_across_pages_keeps_both_page_numbers(chunks):
    chunk = find(chunks, "Clause 3: Copying")[0]
    assert "fine of Rs. 1000" in chunk["text"]
    assert dict((p, True) for p, t in chunk["parts"] if "Clause 3" in t) == {20: True}
    assert any(p == 21 and "Rs. 1000" in t for p, t in chunk["parts"])


def test_sections_are_named(chunks):
    names = {c["section"] for c in chunks}
    assert {"Branch Transfer", "Award of Class", "Betterment", "Supplementary"} <= names
    assert "General" not in names


def test_ingesting_twice_adds_nothing():
    assert ingest.ingest() == ingest.ingest()
