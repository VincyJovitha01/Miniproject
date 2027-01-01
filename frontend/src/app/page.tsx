"use client";

import React, { useState } from "react";
import {
  Upload,
  FileText,
  Network,
  Scale,
  Terminal,
  CheckCircle2,
  Loader2,
  AlertCircle,
  Sparkles,
  Copy,
  Check,
  X,
  BookOpen,
} from "lucide-react";

interface ChunkInfo {
  citation_id: string;
  doc_id: string;
  filename: string;
  page: number;
  bbox: number[];
  text: string;
}

interface GraphNode {
  id: string;
  type: string;
  label: string;
}

interface GraphEdge {
  source: string;
  target: string;
  relation: string;
}

interface DebateRound {
  round: number;
  proposal: {
    proposed_title: string;
    hypothesis: string;
    proposed_architecture: string;
    experimental_plan: string[];
  };
  review: {
    novelty_score: number;
    feasibility_score: number;
    approved: boolean;
    critique: string;
  };
}

export default function ResearchGenAIDashboard() {
  const [files, setFiles] = useState<File[]>([]);
  const [loading, setLoading] = useState(false);
  const [activeStep, setActiveStep] = useState<string>("");
  const [error, setError] = useState<string>("");

  // Pipeline state
  const [chunksById, setChunksById] = useState<Record<string, ChunkInfo>>({});
  const [papers, setPapers] = useState<Record<string, any>>({});
  const [graphData, setGraphData] = useState<{ nodes: GraphNode[]; edges: GraphEdge[] } | null>(null);
  const [synthesis, setSynthesis] = useState<{
    shared_themes: string[];
    contradictions: string[];
    research_gaps: string[];
  } | null>(null);
  const [proposal, setProposal] = useState<DebateRound["proposal"] | null>(null);
  const [debateLog, setDebateLog] = useState<DebateRound[]>([]);
  const [codeArtifact, setCodeArtifact] = useState<{
    filename: string;
    dependencies: string[];
    explanation: string;
    python_code: string;
  } | null>(null);
  const [codeExecution, setCodeExecution] = useState<{
    success: boolean;
    stdout: string;
    stderr: string;
  } | null>(null);

  // UI state
  const [activeTab, setActiveTab] = useState<"synthesis" | "graph" | "debate" | "code">("synthesis");
  const [selectedCitation, setSelectedCitation] = useState<ChunkInfo | null>(null);
  const [copiedCode, setCopiedCode] = useState(false);

  const apiUrl = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      setFiles(Array.from(e.target.files));
      setError("");
    }
  };

  const runAnalysis = async () => {
    if (files.length === 0) {
      setError("Please select at least one PDF research paper first.");
      return;
    }

    setLoading(true);
    setError("");
    setActiveStep("ingest_and_graph");
    setSynthesis(null);
    setGraphData(null);
    setProposal(null);
    setDebateLog([]);
    setCodeArtifact(null);
    setCodeExecution(null);

    const formData = new FormData();
    files.forEach((f) => formData.append("files", f));

    try {
      const response = await fetch(`${apiUrl}/api/analyze`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok || !response.body) {
        throw new Error(`Server error (${response.status}). Ensure FastAPI backend is running.`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const event of events) {
          if (!event.startsWith("data: ")) continue;
          const payload = JSON.parse(event.slice(6));

          if (payload.step === "ingest_and_graph") {
            setChunksById(payload.data.chunks_by_id || {});
            setPapers(payload.data.papers || {});
            setGraphData(payload.data.graph_ui || null);
            setSynthesis(payload.data.synthesis || null);
            setActiveStep("ideation_critic");
            setActiveTab("synthesis");
          } else if (payload.step === "ideation_critic") {
            setProposal(payload.data.proposal || null);
            setDebateLog(payload.data.debate_log || []);
            setActiveStep("code_architect");
            setActiveTab("debate");
          } else if (payload.step === "code_architect") {
            setCodeArtifact(payload.data.code_artifact || null);
            setCodeExecution(payload.data.code_execution || null);
            setActiveStep("complete");
            setActiveTab("code");
          } else if (payload.step === "error") {
            setError(payload.detail || "An error occurred during multi-agent execution.");
          }
        }
      }
    } catch (err: any) {
      setError(err.message || "Failed to connect to ResearchGenAI backend.");
    } finally {
      setLoading(false);
    }
  };

  // Renders text with clickable [DocX_PY_BZ] bounding-box citation badges
  const renderWithCitations = (text: string) => {
    if (!text) return null;
    const parts = text.split(/(\[Doc\d+_P\d+_B\d+\])/g);
    return parts.map((part, i) => {
      const match = part.match(/^\[(Doc\d+_P\d+_B\d+)\]$/);
      if (match) {
        const citeId = match[1];
        const chunk = chunksById[citeId];
        return (
          <button
            key={i}
            onClick={() => chunk && setSelectedCitation(chunk)}
            title={chunk ? `Click to inspect PDF source (${chunk.filename}, Page ${chunk.page})` : "Citation ID"}
            className="mx-1 inline-flex items-center rounded bg-indigo-500/20 px-1.5 py-0.5 font-mono text-xs font-semibold text-indigo-300 border border-indigo-500/40 hover:bg-indigo-500/40 transition cursor-pointer"
          >
            {citeId}
          </button>
        );
      }
      return <span key={i}>{part}</span>;
    });
  };

  const copyCode = () => {
    if (!codeArtifact?.python_code) return;
    navigator.clipboard.writeText(codeArtifact.python_code);
    setCopiedCode(true);
    setTimeout(() => setCopiedCode(false), 2000);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 font-sans">
      {/* Top Navigation Bar */}
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-lg bg-indigo-600/20 border border-indigo-500/30">
              <Sparkles className="w-6 h-6 text-indigo-400" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-white">ResearchGenAI</h1>
              <p className="text-xs text-slate-400">
                Grounded Multi-Agent Literature Synthesis, Peer-Review & Executable Prototyping
              </p>
            </div>
          </div>
          <span className="text-xs px-3 py-1 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
            Zero-Hallucination Grounded Engine
          </span>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-6 py-8 space-y-8">
        {/* Upload & Execution Control Card */}
        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 shadow-xl">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-6">
            <div className="space-y-2 flex-1">
              <h2 className="text-lg font-semibold text-white flex items-center gap-2">
                <Upload className="w-5 h-5 text-indigo-400" />
                Upload Research Papers (PDF)
              </h2>
              <p className="text-sm text-slate-400">
                Upload 1–4 academic PDFs. Agents will extract bounding-box citations, build a cross-paper
                Knowledge Graph, debate novel hypotheses, and execute a verified Python baseline.
              </p>

              <div className="pt-2 flex flex-wrap items-center gap-3">
                <label className="cursor-pointer inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-sm font-medium transition">
                  <FileText className="w-4 h-4 text-indigo-400" />
                  Select PDF Files
                  <input
                    type="file"
                    accept=".pdf"
                    multiple
                    onChange={handleFileChange}
                    className="hidden"
                  />
                </label>

                {files.length > 0 && (
                  <div className="flex flex-wrap gap-2">
                    {files.map((f, idx) => (
                      <span
                        key={idx}
                        className="text-xs bg-slate-800/90 border border-slate-700 px-3 py-1.5 rounded-md text-slate-300"
                      >
                        Doc{idx + 1}: {f.name}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>

            <button
              onClick={runAnalysis}
              disabled={loading || files.length === 0}
              className="px-6 py-3 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-800 disabled:text-slate-500 font-semibold text-white shadow-lg shadow-indigo-600/20 transition flex items-center justify-center gap-2 min-w-[210px] cursor-pointer"
            >
              {loading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  Agents Running...
                </>
              ) : (
                <>
                  <Sparkles className="w-5 h-5" />
                  Run Multi-Agent Pipeline
                </>
              )}
            </button>
          </div>

          {/* Live Multi-Agent Pipeline Tracker */}
          {(loading || activeStep) && (
            <div className="mt-6 pt-6 border-t border-slate-800 grid grid-cols-1 md:grid-cols-3 gap-4">
              {[
                {
                  id: "ingest_and_graph",
                  title: "1. Grounded Ingestion & Knowledge Graph",
                  desc: "PyMuPDF bounding boxes & cross-paper gap synthesis",
                },
                {
                  id: "ideation_critic",
                  title: "2. Researcher ↔ Peer-Reviewer Debate",
                  desc: "Adversarial scoring & strict citation ID auditing",
                },
                {
                  id: "code_architect",
                  title: "3. Executable Code Architect & Sandbox",
                  desc: "Auto-generated Python prototype & live benchmark",
                },
              ].map((stage, idx) => {
                const order = ["ingest_and_graph", "ideation_critic", "code_architect", "complete"];
                const currentIdx = order.indexOf(activeStep);
                const isDone = currentIdx > idx;
                const isCurrent = activeStep === stage.id && loading;

                return (
                  <div
                    key={stage.id}
                    className={`p-4 rounded-xl border transition ${
                      isDone
                        ? "bg-emerald-950/20 border-emerald-500/40"
                        : isCurrent
                        ? "bg-indigo-950/30 border-indigo-500/50"
                        : "bg-slate-900/40 border-slate-800"
                    }`}
                  >
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-sm font-semibold text-white">{stage.title}</span>
                      {isDone ? (
                        <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                      ) : isCurrent ? (
                        <Loader2 className="w-4 h-4 text-indigo-400 animate-spin" />
                      ) : null}
                    </div>
                    <p className="text-xs text-slate-400">{stage.desc}</p>
                  </div>
                );
              })}
            </div>
          )}

          {error && (
            <div className="mt-4 p-4 rounded-xl bg-rose-950/40 border border-rose-500/40 text-rose-300 text-sm flex items-center gap-2">
              <AlertCircle className="w-5 h-5 shrink-0" />
              {error}
            </div>
          )}
        </section>

        {/* Results Workspace */}
        {(synthesis || graphData || proposal || codeArtifact) && (
          <section className="space-y-6">
            {/* Navigation Tabs */}
            <div className="flex flex-wrap gap-2 border-b border-slate-800 pb-3">
              <button
                onClick={() => setActiveTab("synthesis")}
                className={`px-4 py-2 rounded-lg text-sm font-medium flex items-center gap-2 transition cursor-pointer ${
                  activeTab === "synthesis"
                    ? "bg-indigo-600 text-white"
                    : "bg-slate-900 text-slate-400 hover:text-white"
                }`}
              >
                <BookOpen className="w-4 h-4" />
                Cross-Paper Gaps & Synthesis
              </button>
              <button
                onClick={() => setActiveTab("graph")}
                className={`px-4 py-2 rounded-lg text-sm font-medium flex items-center gap-2 transition cursor-pointer ${
                  activeTab === "graph"
                    ? "bg-indigo-600 text-white"
                    : "bg-slate-900 text-slate-400 hover:text-white"
                }`}
              >
                <Network className="w-4 h-4" />
                Knowledge Graph ({graphData?.nodes.length || 0} Nodes)
              </button>
              <button
                onClick={() => setActiveTab("debate")}
                className={`px-4 py-2 rounded-lg text-sm font-medium flex items-center gap-2 transition cursor-pointer ${
                  activeTab === "debate"
                    ? "bg-indigo-600 text-white"
                    : "bg-slate-900 text-slate-400 hover:text-white"
                }`}
              >
                <Scale className="w-4 h-4" />
                Ideation & Peer-Review Critic ({debateLog.length} Rounds)
              </button>
              <button
                onClick={() => setActiveTab("code")}
                className={`px-4 py-2 rounded-lg text-sm font-medium flex items-center gap-2 transition cursor-pointer ${
                  activeTab === "code"
                    ? "bg-indigo-600 text-white"
                    : "bg-slate-900 text-slate-400 hover:text-white"
                }`}
              >
                <Terminal className="w-4 h-4" />
                Executable Code & Sandbox Output
              </button>
            </div>

            {/* TAB 1: Cross-Paper Synthesis */}
            {activeTab === "synthesis" && synthesis && (
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-3">
                  <h3 className="font-semibold text-emerald-400">Shared Themes & Methods</h3>
                  <ul className="space-y-3 text-sm text-slate-300 leading-relaxed">
                    {synthesis.shared_themes.map((item, i) => (
                      <li key={i} className="p-3 rounded-lg bg-slate-950/60 border border-slate-800/80">
                        {renderWithCitations(item)}
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-3">
                  <h3 className="font-semibold text-amber-400">Contradictions & Tensions</h3>
                  <ul className="space-y-3 text-sm text-slate-300 leading-relaxed">
                    {synthesis.contradictions.map((item, i) => (
                      <li key={i} className="p-3 rounded-lg bg-slate-950/60 border border-slate-800/80">
                        {renderWithCitations(item)}
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="rounded-2xl border border-indigo-500/30 bg-indigo-950/10 p-6 space-y-3">
                  <h3 className="font-semibold text-indigo-400">Synthesized Research Gaps</h3>
                  <ul className="space-y-3 text-sm text-slate-200 leading-relaxed">
                    {synthesis.research_gaps.map((item, i) => (
                      <li key={i} className="p-3 rounded-lg bg-slate-950/80 border border-indigo-500/20">
                        {renderWithCitations(item)}
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            )}

            {/* TAB 2: Knowledge Graph Explorer */}
            {activeTab === "graph" && graphData && (
              <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 space-y-6">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-lg font-semibold text-white">Structured Research Knowledge Graph</h3>
                    <p className="text-xs text-slate-400">
                      Extracted entities and directed relations across ingested documents. Click any citation badge to inspect PDF coordinates.
                    </p>
                  </div>
                  <div className="flex gap-3 text-xs">
                    <span className="px-2.5 py-1 rounded bg-indigo-500/20 text-indigo-300 border border-indigo-500/30">Paper</span>
                    <span className="px-2.5 py-1 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">Methodology</span>
                    <span className="px-2.5 py-1 rounded bg-sky-500/20 text-sky-300 border border-sky-500/30">Dataset</span>
                    <span className="px-2.5 py-1 rounded bg-rose-500/20 text-rose-300 border border-rose-500/30">Limitation</span>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {graphData.nodes.map((node) => {
                    const badgeStyle =
                      node.type === "Paper"
                        ? "bg-indigo-500/20 text-indigo-300 border-indigo-500/40"
                        : node.type === "Methodology"
                        ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                        : node.type === "Dataset"
                        ? "bg-sky-500/20 text-sky-300 border-sky-500/40"
                        : "bg-rose-500/20 text-rose-300 border-rose-500/40";

                    return (
                      <div
                        key={node.id}
                        className="p-4 rounded-xl bg-slate-950/70 border border-slate-800 flex flex-col gap-2"
                      >
                        <div className="flex items-center justify-between">
                          <span className={`text-xs font-semibold px-2 py-0.5 rounded border ${badgeStyle}`}>
                            {node.type}
                          </span>
                          <span className="font-mono text-xs text-slate-500">{node.id}</span>
                        </div>
                        <p className="text-sm text-slate-200 leading-relaxed">{renderWithCitations(node.label)}</p>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* TAB 3: Ideation & Peer-Review Critic Loop */}
            {activeTab === "debate" && proposal && (
              <div className="space-y-6">
                <div className="rounded-2xl border border-indigo-500/30 bg-slate-900/80 p-6 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold uppercase tracking-wider text-indigo-400">
                      Synthesized Research Proposal
                    </span>
                    {debateLog.length > 0 && (
                      <div className="flex gap-2 text-xs">
                        <span className="px-3 py-1 rounded-full bg-slate-800 text-slate-200 border border-slate-700">
                          Novelty: <strong>{debateLog[debateLog.length - 1].review.novelty_score}/10</strong>
                        </span>
                        <span className="px-3 py-1 rounded-full bg-slate-800 text-slate-200 border border-slate-700">
                          Feasibility: <strong>{debateLog[debateLog.length - 1].review.feasibility_score}/10</strong>
                        </span>
                      </div>
                    )}
                  </div>

                  <h3 className="text-xl font-bold text-white">{proposal.proposed_title}</h3>

                  <div className="space-y-3 text-sm text-slate-300">
                    <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800">
                      <strong className="text-indigo-300 block mb-1">Hypothesis:</strong>
                      {renderWithCitations(proposal.hypothesis)}
                    </div>
                    <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800">
                      <strong className="text-indigo-300 block mb-1">Proposed Architecture:</strong>
                      {renderWithCitations(proposal.proposed_architecture)}
                    </div>
                    <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800">
                      <strong className="text-indigo-300 block mb-2">Experimental Validation Plan:</strong>
                      <ul className="list-disc pl-5 space-y-1.5">
                        {proposal.experimental_plan.map((step, idx) => (
                          <li key={idx}>{renderWithCitations(step)}</li>
                        ))}
                      </ul>
                    </div>
                  </div>
                </div>

                {/* Peer-Reviewer Audit Log */}
                <div className="space-y-3">
                  <h4 className="text-sm font-semibold text-slate-300 uppercase tracking-wider">
                    Adversarial Peer-Reviewer Audit Log
                  </h4>
                  {debateLog.map((round) => (
                    <div
                      key={round.round}
                      className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 space-y-2"
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-semibold text-amber-400">
                          Review Round #{round.round}
                        </span>
                        <span className="text-xs text-slate-400">
                          Novelty: {round.review.novelty_score}/10 • Feasibility: {round.review.feasibility_score}/10
                        </span>
                      </div>
                      <p className="text-sm text-slate-300 leading-relaxed">{round.review.critique}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* TAB 4: Executable Code & Sandbox Metrics */}
            {activeTab === "code" && codeArtifact && (
              <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
                <div className="lg:col-span-3 rounded-2xl border border-slate-800 bg-slate-900/70 overflow-hidden flex flex-col">
                  <div className="px-5 py-3 bg-slate-900 border-b border-slate-800 flex items-center justify-between">
                    <span className="font-mono text-xs text-indigo-300">{codeArtifact.filename}</span>
                    <button
                      onClick={copyCode}
                      className="inline-flex items-center gap-1.5 text-xs px-3 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 transition cursor-pointer"
                    >
                      {copiedCode ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                      {copiedCode ? "Copied" : "Copy Code"}
                    </button>
                  </div>
                  <pre className="p-5 text-xs font-mono text-slate-200 overflow-x-auto max-h-[480px] leading-relaxed">
                    <code>{codeArtifact.python_code}</code>
                  </pre>
                </div>

                <div className="lg:col-span-2 space-y-4">
                  <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-2">
                    <h4 className="text-sm font-semibold text-white">Prototype Overview</h4>
                    <p className="text-xs text-slate-300 leading-relaxed">{codeArtifact.explanation}</p>
                    <div className="flex flex-wrap gap-1.5 pt-2">
                      {codeArtifact.dependencies.map((dep, i) => (
                        <span
                          key={i}
                          className="text-xs font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700"
                        >
                          {dep}
                        </span>
                      ))}
                    </div>
                  </div>

                  {codeExecution && (
                    <div
                      className={`rounded-2xl border p-5 space-y-3 ${
                        codeExecution.success
                          ? "border-emerald-500/40 bg-emerald-950/15"
                          : "border-rose-500/40 bg-rose-950/15"
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-sm font-semibold text-white flex items-center gap-2">
                          <Terminal className="w-4 h-4 text-emerald-400" />
                          Live Sandbox Execution
                        </span>
                        <span
                          className={`text-xs px-2.5 py-0.5 rounded-full font-medium ${
                            codeExecution.success
                              ? "bg-emerald-500/20 text-emerald-300"
                              : "bg-rose-500/20 text-rose-300"
                          }`}
                        >
                          {codeExecution.success ? "PASSED (Exit 0)" : "FAILED"}
                        </span>
                      </div>
                      <pre className="p-4 rounded-xl bg-slate-950 border border-slate-800 font-mono text-xs text-emerald-300 overflow-x-auto whitespace-pre-wrap">
                        {codeExecution.stdout || codeExecution.stderr}
                      </pre>
                    </div>
                  )}
                </div>
              </div>
            )}
          </section>
        )}
      </main>

      {/* Bounding-Box Grounded Citation Inspector Modal */}
      {selectedCitation && (
        <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="max-w-xl w-full rounded-2xl border border-indigo-500/40 bg-slate-900 p-6 shadow-2xl space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div>
                <span className="font-mono text-sm font-bold text-indigo-400">
                  {selectedCitation.citation_id}
                </span>
                <p className="text-xs text-slate-400">{selectedCitation.filename}</p>
              </div>
              <button
                onClick={() => setSelectedCitation(null)}
                className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex flex-wrap gap-3 text-xs">
              <span className="px-2.5 py-1 rounded bg-slate-800 text-slate-300">
                Page: <strong>{selectedCitation.page}</strong>
              </span>
              <span className="px-2.5 py-1 rounded bg-slate-800 font-mono text-slate-300">
                Bounding Box: [{selectedCitation.bbox.join(", ")}]
              </span>
            </div>

            <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 text-sm text-slate-200 leading-relaxed">
              “{selectedCitation.text}”
            </div>
          </div>
        </div>
      )}
    </div>
  );
}