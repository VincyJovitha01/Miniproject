import os
import sys
import json
from typing import TypedDict, List, Dict, Any, Generator
from langgraph.graph import StateGraph, END

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents.ingestion_agent import extract_grounded_blocks, extract_paper_knowledge
from core.knowledge_graph import ResearchKnowledgeGraph
from agents.ideation_critic_agent import generate_and_critique_idea
from agents.code_architect_agent import generate_and_verify_code

class ResearchState(TypedDict):
    pdf_paths: List[str]
    chunks_by_id: Dict[str, Any]
    papers: Dict[str, Any]
    graph_ui: Dict[str, Any]
    synthesis: Dict[str, Any]
    proposal: Dict[str, Any]
    debate_log: List[Dict[str, Any]]
    code_artifact: Dict[str, Any]
    code_execution: Dict[str, Any]

def node_ingest_and_graph(state: ResearchState) -> Dict[str, Any]:
    """Node 1: Extracts grounded PDF blocks and constructs the NetworkX Knowledge Graph."""
    kg = ResearchKnowledgeGraph()
    for idx, pdf_path in enumerate(state["pdf_paths"], start=1):
        doc_id = f"Doc{idx}"
        chunks = extract_grounded_blocks(pdf_path, doc_id=doc_id)
        knowledge = extract_paper_knowledge(chunks)
        kg.add_paper(doc_id, chunks, knowledge)

    synthesis = kg.analyze_cross_paper_gaps()
    return {
        "chunks_by_id": kg.chunks_by_id,
        "papers": kg.papers,
        "graph_ui": kg.export_for_ui(),
        "synthesis": synthesis
    }

def node_ideation_critic(state: ResearchState) -> Dict[str, Any]:
    """Node 2: Runs the Researcher <-> Peer-Reviewer Critic loop with citation verification."""
    valid_ids = set(state["chunks_by_id"].keys())
    debate_result = generate_and_critique_idea(state["synthesis"], valid_ids, max_rounds=2)
    return {
        "proposal": debate_result["final_proposal"],
        "debate_log": debate_result["debate_log"]
    }

def node_code_architect(state: ResearchState) -> Dict[str, Any]:
    """Node 3: Generates and sandbox-executes a runnable Python baseline prototype."""
    code_result = generate_and_verify_code(state["proposal"], max_retries=2)
    return {
        "code_artifact": code_result["artifact"],
        "code_execution": code_result["execution"]
    }

def build_research_graph():
    """Compiles the end-to-end multi-agent LangGraph workflow."""
    workflow = StateGraph(ResearchState)
    workflow.add_node("ingest_and_graph", node_ingest_and_graph)
    workflow.add_node("ideation_critic", node_ideation_critic)
    workflow.add_node("code_architect", node_code_architect)

    workflow.set_entry_point("ingest_and_graph")
    workflow.add_edge("ingest_and_graph", "ideation_critic")
    workflow.add_edge("ideation_critic", "code_architect")
    workflow.add_edge("code_architect", END)

    return workflow.compile()

def stream_research_pipeline(pdf_paths: List[str]) -> Generator[Dict[str, Any], None, None]:
    """Streams step-by-step state updates for real-time frontend rendering."""
    app = build_research_graph()
    initial_state: ResearchState = {
        "pdf_paths": pdf_paths,
        "chunks_by_id": {},
        "papers": {},
        "graph_ui": {},
        "synthesis": {},
        "proposal": {},
        "debate_log": [],
        "code_artifact": {},
        "code_execution": {}
    }
    for event in app.stream(initial_state):
        for node_name, node_output in event.items():
            yield {"step": node_name, "data": node_output}

if __name__ == "__main__":
    sample_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sample_data")
    pdfs = sorted([
        os.path.join(sample_dir, f)
        for f in os.listdir(sample_dir)
        if f.lower().endswith(".pdf")
    ])[:2]

    print(f"Starting End-to-End LangGraph Pipeline on {len(pdfs)} PDFs...\n")
    for update in stream_research_pipeline(pdfs):
        step = update["step"]
        print(f"---> [NODE COMPLETED]: {step}")
        if step == "ingest_and_graph":
            print(f"     Graph Nodes: {len(update['data']['graph_ui']['nodes'])}, Gaps Found: {len(update['data']['synthesis']['research_gaps'])}")
        elif step == "ideation_critic":
            print(f"     Proposed Title: {update['data']['proposal']['proposed_title']}")
        elif step == "code_architect":
            print(f"     Sandbox Passed: {update['data']['code_execution']['success']}")
            print(f"     Metrics:\n{update['data']['code_execution']['stdout']}")