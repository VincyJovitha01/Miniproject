import os
import sys
import json
import fitz  # PyMuPDF
from typing import List, Dict, Any
from pydantic import BaseModel, Field

# Allow importing from backend/core when running directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.llm_client import get_llm

class PaperKnowledge(BaseModel):
    title: str = Field(description="Full title of the research paper")
    problem_statement: str = Field(description="1-2 sentences describing the core problem, ending with [citation_id]")
    methodology: List[str] = Field(description="Core algorithms, models, or techniques used, each ending with its [citation_id]")
    datasets_and_metrics: List[str] = Field(description="Datasets and evaluation metrics used, each with [citation_id]")
    key_findings: List[str] = Field(description="Quantitative results or main claims, each ending with its [citation_id]")
    limitations: List[str] = Field(description="Acknowledged weaknesses or future work, each ending with its [citation_id]")

def extract_grounded_blocks(pdf_path: str, doc_id: str) -> List[Dict[str, Any]]:
    """
    Extracts paragraph blocks with exact page numbers and bounding-box coordinates
    so every AI claim can be traced back to an exact visual location in the PDF.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    grounded_chunks = []
    with fitz.open(pdf_path) as doc:
        for page_index, page in enumerate(doc):
            page_num = page_index + 1
            blocks = page.get_text("blocks", sort=True)
            for b in blocks:
                x0, y0, x1, y1, text, block_no, block_type = b
                clean_text = " ".join(text.strip().split())
                if block_type == 0 and len(clean_text) > 40:
                    citation_id = f"{doc_id}_P{page_num}_B{block_no}"
                    grounded_chunks.append({
                        "citation_id": citation_id,
                        "doc_id": doc_id,
                        "filename": os.path.basename(pdf_path),
                        "page": page_num,
                        "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                        "text": clean_text
                    })
    return grounded_chunks

def extract_paper_knowledge(chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Uses native JSON mode with Pydantic validation so Groq never fails on tool-choice
    and always returns valid, schema-checked JSON tagged with citation_ids.
    """
    llm = get_llm(fast_mode=False, temperature=0.1)
    structured_llm = llm.with_structured_output(PaperKnowledge, method="json_mode")

    sample_context = "\n".join(
        f"[{c['citation_id']}] {c['text']}" for c in chunks[:20]
    )

    prompt = f"""You are a scientific knowledge extraction agent.
Analyze the grounded text blocks below from a research paper. Each block starts with a [citation_id].
Return ONLY a valid JSON object matching this exact schema:
{{
  "title": "string",
  "problem_statement": "string ending with [citation_id]",
  "methodology": ["string ending with [citation_id]"],
  "datasets_and_metrics": ["string ending with [citation_id]"],
  "key_findings": ["string ending with [citation_id]"],
  "limitations": ["string ending with [citation_id]"]
}}

Strictly use only facts present in the blocks below and attach the exact [citation_id] to every item.

Grounded Blocks:
{sample_context}
"""
    result: PaperKnowledge = structured_llm.invoke(prompt)
    return result.model_dump()

if __name__ == "__main__":
    sample_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sample_data")
    pdfs = [f for f in os.listdir(sample_dir) if f.lower().endswith(".pdf")] if os.path.exists(sample_dir) else []

    if not pdfs:
        print(f"[INFO] Please place at least one PDF file inside: {sample_dir}")
    else:
        test_pdf = os.path.join(sample_dir, pdfs[0])
        print(f"Processing: {pdfs[0]}...")
        blocks = extract_grounded_blocks(test_pdf, doc_id="Doc1")
        print(f"[SUCCESS] Extracted {len(blocks)} grounded blocks with bounding boxes.")

        knowledge = extract_paper_knowledge(blocks)
        print("\n[SUCCESS] Structured Knowledge Graph Node:")
        print(json.dumps(knowledge, indent=2))