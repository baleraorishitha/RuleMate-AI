# RuleMate AI: design note

**Goal:** answer questions from the regulations only, with a section and page a student can check.

## Chunking

- **Structure first.** Section headings in the PDF are printed in orange, so the parser detects them by
  colour. A chunk never crosses a section boundary.
- **Whole rules.** Bullets, clauses, definitions and question-answer pairs are kept whole, then packed
  to about 900 characters. A short last rule is repeated in the next chunk as overlap. A clause always
  stays with its penalty, even across a page break (Clause 3 starts on page 20 and ends on page 21).
- **Tables.** Each row becomes a sentence such as `Letter Grade: A | Grade Point: 8 | Percentage of marks:
  70 - 79`. The grading tables on page 15 and the degree table on page 4 are pictures, so ordinary text
  extraction misses them. We find the table lines and read each cell with OCR.
- **Metadata.** Every chunk stores its section and the page of each part of its text.
- The index stores a fingerprint of the PDF and settings, so running ingestion again adds no duplicates.

## Retrieval

1. The question is split into parts, because many questions ask two things from two sections.
2. Each part is searched by **meaning** (`bge-small-en-v1.5` embeddings in ChromaDB) and by **keywords**
   (BM25). Keywords catch exact terms such as "CGPA" or "Clause 6".
3. The two rankings are merged, then a **cross-encoder** reads each question-passage pair and reorders them.
4. The best 12 passages go to the AI model (Gemini, or Groq as the backup), shared fairly between the parts of the question.

Embeddings and reranking run locally and cost nothing.

## Prompt and safety

- The model receives numbered passages and must use only those, state conflicts between rules, avoid
  deciding eligibility, and return JSON with an answer, an evidence status and **exact quotes**.
- The code then **searches for every quote in the retrieved text**. A quote that is not there is removed. The
  section, page and excerpt shown to the student come from our index, never from the AI.
- If no quote survives, the answer is replaced with "This information is not available in the provided
  academic regulations."
- A draft that fails a check gets one automatic second attempt.
- Numbers in the answer that appear in neither the passages nor the question are flagged.
- **Trust meter:** *strong* means fully answered with every quote verified and no flagged number;
  *partial* means incomplete or flagged; *insufficient* means no verified evidence.

## Known limits

- AI wording varies between runs. The most common slip we saw was a correct answer that left out one condition,
  mainly from the smaller backup models, so the strongest model is always tried first.
- Quote checking proves the cited text is real. It does not prove the AI interpreted it correctly, so
  the passage is always shown beside the answer.
- The document differs with itself in places (for example, attendance slightly below 75% on pages 11 and
  27). RuleMate is told to report both rules.
