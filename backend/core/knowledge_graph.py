import os
import sys
import json
import networkx as nx
from typing import List, Dict, Any
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.llm_client import get_llm

class CrossPaperSynthesis(BaseModel):
    shared_themes: List[str] = Field(description="Shared datasets, algorithms, or themes across papers with [citation_ids]")
    contradictions: List[str] = Field(description="Conflicting findings, assumptions, or limitations across papers with [citation_ids]")
    research_gaps: List[str] = Field(description="Unaddressed problems or open opportunities synthesized from all papers with [citation_ids]")

class ResearchKnowledgeGraph:
    def __init__(self):
        self.graph = nx.DiGraph()
        self.chunks_by_id: Dict[str, Dict[str, Any]] = {}
        self.papers: Dict[str, Dict[str, Any]] = {}

    def add_paper(self, doc_id: str, chunks: List[Dict[str, Any]], knowledge: Dict[str, Any]):
        """Adds a paper, its grounded bounding-box chunks, and its entity nodes into NetworkX."""
        self.papers[doc_id] = knowledge
        for chunk in chunks:
            self.chunks_by_id[chunk["citation_id"]] = chunk

        # Add main Paper node
        self.graph.add_node(doc_id, type="Paper", label=knowledge["title"])

        # Add Methodology, Dataset, and Limitation nodes linked to this Paper
        for idx, method in enumerate(knowledge.get("methodology", [])):
            node_id = f"{doc_id}_M{idx}"
            self.graph.add_node(node_id, type="Methodology", label=method)
            self.graph.add_edge(doc_id, node_id, relation="USES_METHOD")

        for idx, ds in enumerate(knowledge.get("datasets_and_metrics", [])):
            node_id = f"{doc_id}_D{idx}"
            self.graph.add_node(node_id, type="Dataset", label=ds)
            self.graph.add_edge(doc_id, node_id, relation="EVALUATED_ON")

        for idx, lim in enumerate(knowledge.get("limitations", [])):
            node_id = f"{doc_id}_L{idx}"
            self.graph.add_node(node_id, type="Limitation", label=lim)
            self.graph.add_edge(doc_id, node_id, relation="HAS_LIMITATION")

    def analyze_cross_paper_gaps(self) -> Dict[str, Any]:
        """Synthesizes shared themes, contradictions, and research gaps across all ingested papers."""
        llm = get_llm(fast_mode=False, temperature=0.2)
        structured_llm = llm.with_structured_output(CrossPaperSynthesis, method="json_mode")

        papers_summary = json.dumps(self.papers, indent=2)
        prompt = f"""You are a senior scientific synthesis agent.
Analyze the extracted structured knowledge from the uploaded research papers below.
Identify:
1. "shared_themes": common methods, datasets, or conclusions across papers.
2. "contradictions": conflicting claims, different dataset assumptions, or opposing results between papers (or internal tensions if only 1 paper is present).
3. "research_gaps": high-impact open problems that bridge these papers' limitations.

Return ONLY a valid JSON object matching this exact schema:
{{
  "shared_themes": ["string with [citation_ids]"],
  "contradictions": ["string with [citation_ids]"],
  "research_gaps": ["string with [citation_ids]"]
}}

Preserve all [citation_ids] from the input so every claim remains verifiable.

Ingested Papers:
{papers_summary}
"""
        result: CrossPaperSynthesis = structured_llm.invoke(prompt)
        return result.model_dump()

    def export_for_ui(self) -> Dict[str, Any]:
        """Exports nodes and edges in a clean format for React/Next.js graph visualization."""
        nodes = [{"id": n, **data} for n, data in self.graph.nodes(data=True)]
        edges = [{"source": u, "target": v, **data} for u, v, data in self.graph.edges(data=True)]
        return {"nodes": nodes, "edges": edges}

if __name__ == "__main__":
    from agents.ingestion_agent import extract_grounded_blocks, extract_paper_knowledge

    sample_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sample_data")
    pdfs = sorted([f for f in os.listdir(sample_dir) if f.lower().endswith(".pdf")])

    kg = ResearchKnowledgeGraph()
    for idx, pdf_name in enumerate(pdfs[:3], start=1):
        doc_id = f"Doc{idx}"
        pdf_path = os.path.join(sample_dir, pdf_name)
        print(f"Ingesting {doc_id}: {pdf_name}...")
        chunks = extract_grounded_blocks(pdf_path, doc_id=doc_id)
        knowledge = extract_paper_knowledge(chunks)
        kg.add_paper(doc_id, chunks, knowledge)

    ui_graph = kg.export_for_ui()
    print(f"\n[SUCCESS] Knowledge Graph built: {len(ui_graph['nodes'])} nodes, {len(ui_graph['edges'])} edges.")

    synthesis = kg.analyze_cross_paper_gaps()
    print("\n[SUCCESS] Cross-Paper Contradictions & Research Gaps:")
    print(json.dumps(synthesis, indent=2))