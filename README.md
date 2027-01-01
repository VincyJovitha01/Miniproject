## ResearchGenAI
ResearchGenAI: A Multi-Agent AI Research & Development Assistant
An intelligent, source-grounded research assistant designed to automate PDF ingestion, knowledge graph construction, multi-agent literature critique, and code prototyping.

## About
ResearchGenAI is a full-stack, multi-agent AI system that streamlines academic and technical literature workflows. Traditional research tools require manual reading, fragmented note-taking, and separate environments for validating ideas and writing code. This project addresses those challenges by orchestrating specialized AI agents using LangGraph and Groq LPU inference to ingest research PDFs, extract structured knowledge graphs, simulate Researcher/Peer-Reviewer critiques, and generate sandboxed implementation prototypes—all streamed in real time to an interactive web interface.

## Features
Multi-agent orchestration powered by LangGraph for modular research workflows

Automated PDF parsing and ingestion using PyMuPDF

Structured knowledge graph construction and visualization with NetworkX

Dual-persona ideation and critique (Researcher & Peer-Reviewer agents)

Automated code architecting and sandboxed evaluation metrics

Real-time Server-Sent Events (SSE) streaming for responsive feedback

FastAPI backend deployed on Render with a Next.js 16.4.6 frontend

Source-aware responses grounded directly in uploaded research papers

## Requirements
Operating System: Windows 10/11, Ubuntu 20.04+, or macOS

Development Environment: Python 3.10+ with virtual environment (`venv`) and Node.js 18+

Agent & LLM Frameworks: LangGraph, Groq API (LPU inference)

Document & Graph Processing: PyMuPDF, NetworkX

Backend Framework: FastAPI with Uvicorn

Frontend Framework: Next.js 16.4.6 (with Turbopack), React, Tailwind CSS, lucide-react

Deployment & Version Control: Git/GitHub, Render (backend), Vercel (optional frontend)

## Results and Impact
Evaluations conducted using sample research papers (including emotion recognition comparative analysis and privacy-preserving multi-objective autoencoder approaches) demonstrate that ResearchGenAI reliably extracts core concepts, builds coherent knowledge graphs, and produces actionable critique and code prototypes via real-time SSE streaming.

This project highlights the potential of source-grounded, multi-agent LLM orchestration in accelerating academic R&D and provides a foundation for future extensions such as broader document formats, expanded sandbox environments, and collaborative research workspaces.

## Articles published / References
1. A. Vaswani et al., “Attention is all you need,” Advances in Neural Information Processing Systems, vol. 30, 2017.

2. P. Lewis et al., “Retrieval-augmented generation for knowledge-intensive NLP tasks,” Advances in Neural Information Processing Systems, vol. 33, pp. 9459–9474, 2020.

3. S. Yao et al., “ReAct: Synergizing reasoning and acting in language models,” International Conference on Learning Representations (ICLR), 2023.

4. Q. Wu et al., “AutoGen: Enabling next-gen LLM applications via multi-agent conversation,” arXiv preprint arXiv:2308.08155, 2023.

5. LangChain Inc., “LangGraph: Build resilient language agents as graphs,” Technical Documentation, 2024.
