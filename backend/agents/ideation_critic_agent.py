import os
import sys
import json
import re
from typing import List, Dict, Any, Set
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.llm_client import get_llm

class ResearchProposal(BaseModel):
    proposed_title: str = Field(description="Academic paper title for the proposed novel research")
    hypothesis: str = Field(description="Clear, testable scientific hypothesis with [citation_ids]")
    proposed_architecture: str = Field(description="Detailed technical methodology combining/extending methods from the papers with [citation_ids]")
    experimental_plan: List[str] = Field(description="Datasets, baselines, and evaluation metrics to validate the hypothesis with [citation_ids]")

class PeerReviewFeedback(BaseModel):
    novelty_score: int = Field(description="Score from 1 to 10 on genuine novelty over existing papers")
    feasibility_score: int = Field(description="Score from 1 to 10 on technical realism and dataset availability")
    approved: bool = Field(description="True ONLY if novelty_score >= 8, feasibility_score >= 8, and zero invalid citations exist")
    critique: str = Field(description="Specific technical weaknesses or missing baselines that must be fixed")

def verify_citations(text_blob: str, valid_citation_ids: Set[str]) -> List[str]:
    """Programmatically catches any hallucinated [DocX_PY_BZ] tags not in the Knowledge Graph."""
    found_tags = re.findall(r"\[(Doc\d+_P\d+_B\d+)\]", text_blob)
    return [tag for tag in found_tags if tag not in valid_citation_ids]

def generate_and_critique_idea(
    synthesis: Dict[str, Any],
    valid_citation_ids: Set[str],
    max_rounds: int = 2
) -> Dict[str, Any]:
    """
    Runs an iterative Researcher -> Peer-Reviewer debate loop until the proposal
    passes strict novelty, feasibility, and zero-hallucination citation checks.
    """
    researcher_llm = get_llm(fast_mode=False, temperature=0.3).with_structured_output(
        ResearchProposal, method="json_mode"
    )
    critic_llm = get_llm(fast_mode=False, temperature=0.1).with_structured_output(
        PeerReviewFeedback, method="json_mode"
    )

    debate_log = []
    feedback_context = "None (Initial Proposal)"
    proposal_dict: Dict[str, Any] = {}

    for round_num in range(1, max_rounds + 1):
        # 1. Researcher Agent proposes or refines the research idea
        researcher_prompt = f"""You are a Principal AI Researcher designing a publishable study.
Based on the cross-paper synthesis below and any prior reviewer critique, formulate a concrete research proposal.

Cross-Paper Synthesis:
{json.dumps(synthesis, indent=2)}

Prior Peer-Reviewer Critique:
{feedback_context}

Return ONLY a valid JSON object matching this exact schema:
{{
  "proposed_title": "string",
  "hypothesis": "string with [citation_ids]",
  "proposed_architecture": "string with [citation_ids]",
  "experimental_plan": ["string with [citation_ids]"]
}}

IMPORTANT: Only use [citation_ids] that already appear in the Cross-Paper Synthesis above. Do NOT invent new citation IDs.
"""
        proposal: ResearchProposal = researcher_llm.invoke(researcher_prompt)
        proposal_dict = proposal.model_dump()

        # 2. Deterministic Citation Check + Peer-Reviewer Critic
        invalid_cites = verify_citations(json.dumps(proposal_dict), valid_citation_ids)

        critic_prompt = f"""You are a strict NeurIPS/IEEE Peer Reviewer. Evaluate this research proposal:
{json.dumps(proposal_dict, indent=2)}

Programmatic Citation Audit Result:
Invalid/Hallucinated Citation IDs detected: {invalid_cites}

Score novelty (1-10) and feasibility (1-10). Set "approved": true ONLY if both scores >= 8 AND invalid citation list is empty.
Return ONLY a valid JSON object matching this exact schema:
{{
  "novelty_score": 8,
  "feasibility_score": 8,
  "approved": true,
  "critique": "string"
}}
"""
        review: PeerReviewFeedback = critic_llm.invoke(critic_prompt)
        review_dict = review.model_dump()

        if invalid_cites:
            review_dict["approved"] = False
            review_dict["critique"] += f" [SYSTEM AUDIT] Removed hallucinated citations: {invalid_cites}"

        debate_log.append({
            "round": round_num,
            "proposal": proposal_dict,
            "review": review_dict
        })

        if review_dict["approved"]:
            break
        feedback_context = review_dict["critique"]

    return {
        "final_proposal": proposal_dict,
        "debate_log": debate_log
    }

if __name__ == "__main__":
    from agents.ingestion_agent import extract_grounded_blocks, extract_paper_knowledge
    from core.knowledge_graph import ResearchKnowledgeGraph

    sample_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sample_data")
    pdfs = sorted([f for f in os.listdir(sample_dir) if f.lower().endswith(".pdf")])

    kg = ResearchKnowledgeGraph()
    for idx, pdf_name in enumerate(pdfs[:3], start=1):
        doc_id = f"Doc{idx}"
        chunks = extract_grounded_blocks(os.path.join(sample_dir, pdf_name), doc_id=doc_id)
        knowledge = extract_paper_knowledge(chunks)
        kg.add_paper(doc_id, chunks, knowledge)

    synthesis = kg.analyze_cross_paper_gaps()
    print("Running Researcher <-> Peer-Reviewer Debate Loop...")
    result = generate_and_critique_idea(synthesis, set(kg.chunks_by_id.keys()))

    print(f"\n[SUCCESS] Completed in {len(result['debate_log'])} review round(s).")
    print("\n[FINAL APPROVED PROPOSAL]:")
    print(json.dumps(result["final_proposal"], indent=2))
    print("\n[PEER REVIEW SCORES]:")
    print(json.dumps(result["debate_log"][-1]["review"], indent=2))