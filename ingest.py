"""Turn the regulations PDF into a searchable ChromaDB index.

    python ingest.py           build the index (skipped if already up to date)
    python ingest.py --force   rebuild it from scratch
    python ingest.py --show    print every chunk without storing anything

Steps: read lines -> find sections -> read tables (text AND image tables)
       -> group into chunks -> embed locally -> store in ChromaDB.
"""
import argparse
import hashlib
import json
import re
import sys

import chromadb
import cv2
import numpy as np
import pymupdf

from config import COLLECTION, DB_PATH, EMBED_MODEL, PDF_PATH, load_local_model

PIPELINE_VERSION = "2"       # change this when the chunking logic changes
MAX_CHARS = 900              # target chunk size
OVERLAP_CHARS = 250          # a trailing rule up to this size is repeated in the next chunk
SECTION_COLOR = 0xFF4500     # section headings are printed in orange
CHAPTER_COLOR = 0x00008B     # chapter titles are printed in dark blue
BULLETS = "\ufffd\u2022\uf0b7\u27a2\uf0d8\u25aa\u25cf"

_ocr = None


# ---------------------------------------------------------------- OCR helpers
def ocr_text(img) -> str:
    """OCR one line of text."""
    global _ocr
    if _ocr is None:
        import logging
        from rapidocr import RapidOCR
        _ocr = RapidOCR()
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    out = _ocr(img, use_det=False, use_cls=False)
    return (out.txts[0] if out.txts else "").strip()


def _runs(mask, max_gap):
    """Group True positions into [start, end] runs."""
    runs = []
    for i in np.where(mask)[0]:
        if runs and i - runs[-1][1] <= max_gap:
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i)])
    return runs


def ocr_cell(cell) -> str:
    """OCR a table cell, one text line at a time."""
    ink = cell.min(axis=2) < 130
    parts = []
    for y0, y1 in _runs(ink.any(axis=1), 5):
        if y1 - y0 < 8:                      # specks and rule fragments
            continue
        # Justified text leaves wide gaps that OCR would swallow, so read each side by itself.
        for x0, x1 in _runs(ink[y0:y1 + 1].any(axis=0), y1 - y0):
            crop = cell[max(0, y0 - 6):y1 + 7, max(0, x0 - 12):x1 + 13]
            crop = cv2.copyMakeBorder(crop, 10, 10, 20, 20, cv2.BORDER_REPLICATE)
            parts.append(ocr_text(crop))
    return " ".join(p for p in parts if p)


def render(page, bbox, zoom=4):
    px = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=bbox)
    return np.frombuffer(px.samples, np.uint8).reshape(px.h, px.w, px.n)[:, :, :3].copy()


def read_image_table(page, bbox) -> list[list[str]]:
    """Find the ruled grid in an image and OCR every cell."""
    img = render(page, bbox)
    dark = (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) < 110).astype(np.uint8)
    h, w = dark.shape
    horizontal = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, w // 4), np.uint8))
    vertical = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((h // 4, 1), np.uint8))
    rows = _runs(horizontal.sum(axis=1) > w / 2, 6)
    cols = _runs(vertical.sum(axis=0) > h / 2, 6)
    return [
        [ocr_cell(img[top[1] + 5:bottom[0] - 4, left[1] + 5:right[0] - 4])
         for left, right in zip(cols, cols[1:])]
        for top, bottom in zip(rows, rows[1:])
    ]


# -------------------------------------------------------------- table to text
def table_to_rows(grid) -> list[str]:
    """Turn a table into 'Header: value | Header: value' lines, one per row.

    Each row then makes sense on its own, for both the search and the LLM.
    """
    grid = [[(c or "").strip() for c in row] for row in grid]
    keep = [i for i in range(len(grid[0])) if any(row[i] for row in grid)]
    grid = [[row[i] for i in keep] for row in grid]
    if len(grid) < 2:
        return []

    # The header may span several rows: stop before the first row with a value.
    head_rows = 1
    if any(not c for c in grid[0]):
        while head_rows < len(grid) - 1 and not any(re.fullmatch(r"[\d\s.]+", c) for c in grid[head_rows]):
            head_rows += 1
        if head_rows == len(grid) - 1 and not any(re.fullmatch(r"[\d\s.]+", c) for c in grid[-1]):
            head_rows = 1
    header = ["\n".join(filter(None, (r[i] for r in grid[:head_rows]))) for i in range(len(keep))]

    lines = []
    for row in grid[head_rows:]:
        cells = []
        for head, value in zip(header, row):
            subheads, values = head.split("\n")[-1].split(), value.split()
            main = " ".join(head.split("\n")[:-1])
            if main and len(values) > 1 and len(subheads) == len(values) and all(v.isdigit() for v in values):
                # Two narrow columns read as one, e.g. "(A+B) B" over "40 40".
                cells += [f"{main} {s}: {v}" for s, v in zip(subheads, values)]
                continue
            head = " ".join(head.split())
            value = " ".join(value.split())
            if "letter" in head.lower() and value == "0":
                value = "O"                  # OCR cannot tell the letter O from zero
            cells.append(f"{head}: {value}" if head else value)
        lines.append(" | ".join(c for c in cells if c))
    return lines


# -------------------------------------------------------------- reading lines
def read_page(page) -> list[dict]:
    """Return the page content top to bottom as lines and table rows."""
    items, boxes = [], []

    for table in page.find_tables().tables:
        boxes.append(pymupdf.Rect(table.bbox))
        for i, row in enumerate(table_to_rows(table.extract())):
            items.append(dict(y=table.bbox[1] + i / 100, x=51, text=row, kind="table", bold=False))

    for info in page.get_image_info():
        x0, y0, x1, y1 = info["bbox"]
        if x1 - x0 < 40:                     # a symbol placed inside a sentence
            symbol = ocr_cell(render(page, info["bbox"], 8))
            if symbol:
                items.append(dict(y=(y0 + y1) / 2 - 3, x=x0, text=symbol, kind="text", bold=False))
            continue
        for i, row in enumerate(table_to_rows(read_image_table(page, info["bbox"]))):
            items.append(dict(y=y0 + i / 100, x=51, text=row, kind="table", bold=False))

    lines = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            x, y = line["bbox"][0], line["bbox"][1]
            text = "".join(s["text"] for s in line["spans"]).strip()
            if text.startswith(("Y25: B.Tech.", "Koneru Lakshmaiah Education Foundation")) or y < 40:
                continue                     # running header and footer
            if any(pymupdf.Point(x + 2, y + 4) in box for box in boxes):
                continue                     # already read as a table
            color = spans[0]["color"]
            kind = {SECTION_COLOR: "section", CHAPTER_COLOR: "chapter"}.get(color, "text")
            bold = all("Bold" in s["font"] for s in spans if s["text"].strip(BULLETS + " "))
            lines.append(dict(y=y, x=x, text=text, kind=kind, bold=bold,
                              lead_bold="Bold" in spans[0]["font"]))

    # Bullets and symbols are separate pieces at the same height: join them.
    pieces = sorted(lines + [i for i in items if i["kind"] == "text"], key=lambda l: l["y"])
    row_y = None
    for piece in pieces:
        if row_y is None or piece["y"] - row_y >= 6:
            row_y = piece["y"]
        piece["row"] = row_y
    pieces.sort(key=lambda l: (l["row"], l["x"]))
    merged = []
    for piece in pieces:
        last = merged[-1] if merged else None
        if last and last["kind"] == piece["kind"] == "text" and piece["row"] == last["row"]:
            only_bullet = not last["text"].strip(BULLETS + " ")
            last["text"] += " " + piece["text"]
            last["bold"] = piece["bold"] if only_bullet else last["bold"] and piece["bold"]
        else:
            merged.append(dict(piece))
    return sorted(merged + [i for i in items if i["kind"] == "table"], key=lambda l: l["y"])


# ------------------------------------------------------------ building chunks
STARTS_UNIT = re.compile(r"^(?:\([a-z]+\)|Q\s*:|Clause \d+|Note:)")
GLUE_TO_PREVIOUS = re.compile(r"^(?:A:|Penalty:)")   # an answer or penalty stays with its rule


def clean(text: str) -> str:
    text = re.sub(f"[{BULLETS}]", "\u2022", text)
    return re.sub(r"\s+", " ", text).strip()


def build_units(doc) -> list[dict]:
    """Group lines into complete rules, remembering the page of every part."""
    units, section, sub = [], "General", ""
    for page_no, page in enumerate(doc, start=1):
        for line in read_page(page):
            text = clean(line["text"])
            if not text:
                continue
            if line["kind"] in ("section", "chapter"):
                section, sub = text, ""
                continue
            is_sub = (line["bold"] and line["x"] < 60 and text.endswith(":")
                      and not text.startswith(("\u2022", "Clause", "Q", "Note")))
            if is_sub:
                sub = text.rstrip(":")
                continue
            table = line["kind"] == "table"
            same = units and units[-1]["section"] == section and units[-1]["sub"] == sub
            starts = table or text.startswith("\u2022") or STARTS_UNIT.match(text) or \
                (section == "Terminology" and line.get("lead_bold"))
            glue = GLUE_TO_PREVIOUS.match(text)
            if same and not units[-1]["table"] and (glue or not starts):
                parts = units[-1]["parts"]
                if parts[-1][0] == page_no:
                    sep = "" if re.search(r"\w-$", parts[-1][1]) else " "
                    parts[-1][1] += ("\n" if glue else sep) + text
                else:
                    parts.append([page_no, text])
            else:
                units.append(dict(section=section, sub=sub, table=table, parts=[[page_no, text]]))
    return units


def unit_len(unit) -> int:
    return sum(len(t) for _, t in unit["parts"])


def build_chunks(doc) -> list[dict]:
    """Pack whole rules into chunks. A chunk never crosses a section boundary."""
    groups = []
    for unit in build_units(doc):
        key = (unit["section"], unit["sub"])
        if not groups or groups[-1][0] != key:
            groups.append((key, []))
        groups[-1][1].append(unit)

    chunks = []

    def emit(key, units):
        parts = []
        for unit in units:
            for page, text in unit["parts"]:
                if parts and parts[-1][0] == page:
                    parts[-1][1] += "\n" + text
                else:
                    parts.append([page, text])
        section = " \u203a ".join(filter(None, key))
        text = "\n".join(t for _, t in parts)
        chunks.append(dict(
            id=f"c{len(chunks):03d}-{hashlib.sha1((section + text).encode()).hexdigest()[:8]}",
            section=section, text=text, parts=parts,
            page_start=parts[0][0], page_end=parts[-1][0],
            has_table=any(u["table"] for u in units)))

    for key, units in groups:
        table_group = any(u["table"] for u in units)
        limit = MAX_CHARS * 2 if table_group else MAX_CHARS      # keep tables whole
        current = []
        for i, unit in enumerate(units):
            leftover = sum(map(unit_len, units[i:]))
            # A short leftover joins this chunk instead of becoming a tiny orphan.
            if current and leftover > OVERLAP_CHARS and sum(map(unit_len, current)) + unit_len(unit) > limit:
                emit(key, current)
                current = [current[-1]] if unit_len(current[-1]) <= OVERLAP_CHARS else []
            current.append(unit)
        emit(key, current)
    return chunks


# -------------------------------------------------------------- storing
def fingerprint() -> str:
    raw = PDF_PATH.read_bytes() + f"{PIPELINE_VERSION}{EMBED_MODEL}{MAX_CHARS}{OVERLAP_CHARS}".encode()
    return hashlib.sha256(raw).hexdigest()


def ingest(force=False) -> int:
    """Build the index if needed. Returns the number of chunks stored."""
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Put the regulations PDF at {PDF_PATH}")
    client = chromadb.PersistentClient(path=str(DB_PATH))
    mark = fingerprint()
    if COLLECTION in [c.name for c in client.list_collections()]:
        existing = client.get_collection(COLLECTION, embedding_function=None)
        meta = existing.metadata or {}
        if not force and meta.get("fingerprint") == mark and existing.count() == meta.get("chunks"):
            print(f"Index is already up to date ({existing.count()} chunks). Nothing to do.")
            return existing.count()
        client.delete_collection(COLLECTION)      # never mix old and new chunks

    with pymupdf.open(PDF_PATH) as doc:
        pages = len(doc)
        chunks = build_chunks(doc)
    from sentence_transformers import SentenceTransformer
    model = load_local_model(SentenceTransformer, EMBED_MODEL)
    vectors = model.encode([f"{c['section']}\n{c['text']}" for c in chunks], normalize_embeddings=True)
    collection = client.create_collection(
        COLLECTION, embedding_function=None,
        metadata={"hnsw:space": "cosine", "fingerprint": mark, "chunks": len(chunks), "pages": pages})
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vectors.tolist(),
        metadatas=[dict(section=c["section"], page_start=c["page_start"], page_end=c["page_end"],
                        has_table=c["has_table"], order=i, parts=json.dumps(c["parts"]))
                   for i, c in enumerate(chunks)])
    print(f"Stored {len(chunks)} chunks from {pages} pages in {DB_PATH.name}/")
    return len(chunks)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="rebuild the index")
    parser.add_argument("--show", action="store_true", help="print the chunks only")
    args = parser.parse_args()
    if args.show:
        with pymupdf.open(PDF_PATH) as document:
            for c in build_chunks(document):
                print(f"\n=== {c['id']} | {c['section']} | p{c['page_start']}-{c['page_end']} | {len(c['text'])} chars\n{c['text']}")
    else:
        ingest(force=args.force)
