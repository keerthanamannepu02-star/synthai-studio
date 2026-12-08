"use client";

import React, { useState, useEffect } from "react";
import {
  FileText,
  Upload,
  Send,
  Network,
  HelpCircle,
  BookOpen,
  Sparkles,
  CheckCircle2,
  Loader2,
  Plus,
  Trash2,
  Globe,
} from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

interface Citation {
  chunk_id: string;
  source_name: string;
  page_number: number;
  text: string;
  score: number;
  bm25_score?: number;
}

interface Evaluation {
  score: number;
  verdict: string;
  reason: string;
}

interface Message {
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  evaluation?: Evaluation;
}

interface ConceptNode {
  id: string;
  label: string;
  summary: string;
}

interface ConceptEdge {
  source: string;
  target: string;
  relation: string;
}

interface QuizQuestion {
  question: string;
  options: string[];
  correct_index: number;
  explanation: string;
}

export default function ResearchWorkspace() {
  const [sources, setSources] = useState<{ name: string; chunks: number }[]>([]);
  const [uploading, setUploading] = useState(false);
  const [urlInput, setUrlInput] = useState("");
  const [noteTitle, setNoteTitle] = useState("");
  const [noteContent, setNoteContent] = useState("");
  const [showNoteModal, setShowNoteModal] = useState(false);

  const [activeTab, setActiveTab] = useState<"chat" | "map" | "quiz">("chat");
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loadingChat, setLoadingChat] = useState(false);
  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null);

  const [conceptMap, setConceptMap] = useState<{
    topic: string;
    nodes: ConceptNode[];
    edges: ConceptEdge[];
  } | null>(null);
  const [loadingMap, setLoadingMap] = useState(false);

  const [quiz, setQuiz] = useState<QuizQuestion[]>([]);
  const [selectedAnswers, setSelectedAnswers] = useState<Record<number, number>>({});
  const [loadingQuiz, setLoadingQuiz] = useState(false);

  // Load saved sources from Qdrant whenever the page opens
  const fetchSources = async () => {
    try {
      const res = await fetch(`${API_BASE}/sources`);
      if (res.ok) {
        const data = await res.json();
        setSources(data.sources || []);
      }
    } catch {
      // Backend might still be starting
    }
  };

  useEffect(() => {
    fetchSources();
  }, []);

  const handleDeleteSource = async (name: string) => {
    try {
      const res = await fetch(`${API_BASE}/sources/${encodeURIComponent(name)}`, {
        method: "DELETE",
      });
      if (res.ok) {
        setSources((prev) => prev.filter((s) => s.name !== name));
        if (selectedCitation?.source_name === name) setSelectedCitation(null);
      }
    } catch {
      alert("Could not delete source.");
    }
  };

  const handlePdfUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploading(true);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_BASE}/ingest/pdf`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (res.ok) {
        await fetchSources();
      } else {
        alert(data.detail || "Upload failed");
      }
    } catch {
      alert("Could not connect to backend.");
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const handleAddUrl = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!urlInput.trim() || uploading) return;

    setUploading(true);
    try {
      const res = await fetch(`${API_BASE}/ingest/url`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: urlInput.trim() }),
      });
      const data = await res.json();
      if (res.ok) {
        setUrlInput("");
        await fetchSources();
      } else {
        alert(data.detail || "Failed to read URL");
      }
    } catch {
      alert("Could not connect to backend.");
    } finally {
      setUploading(false);
    }
  };

  const handleAddNote = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!noteTitle.trim() || !noteContent.trim()) return;

    setUploading(true);
    try {
      const res = await fetch(`${API_BASE}/ingest/text`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: noteTitle, content: noteContent }),
      });
      if (res.ok) {
        await fetchSources();
        setNoteTitle("");
        setNoteContent("");
        setShowNoteModal(false);
      }
    } finally {
      setUploading(false);
    }
  };

  const handleSendMessage = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || loadingChat) return;

    const question = input;
    setInput("");
    setMessages((prev) => [...prev, { role: "user", content: question }]);
    setLoadingChat(true);

    try {
      const res = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: 5 }),
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(errText || `Server error ${res.status}`);
      }
      const data = await res.json();
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: data.answer, citations: data.citations, evaluation: data.evaluation,},
      ]);
      if (data.citations?.length > 0) {
        setSelectedCitation(data.citations[0]);
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Error connecting to AI server.";
      setMessages((prev) => [...prev, { role: "assistant", content: msg }]);
    } finally {
      setLoadingChat(false);
    }
  };

  const handleGenerateMap = async () => {
    setLoadingMap(true);
    try {
      const res = await fetch(`${API_BASE}/synthesize/concept-map`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: "core concepts and relationships" }),
      });
      if (res.ok) {
        const data = await res.json();
        setConceptMap(data);
      } else {
        alert("Please upload at least one source first!");
      }
    } finally {
      setLoadingMap(false);
    }
  };

  const handleGenerateQuiz = async () => {
    setLoadingQuiz(true);
    setSelectedAnswers({});
    try {
      const res = await fetch(`${API_BASE}/synthesize/quiz`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: "key concepts and facts" }),
      });
      if (res.ok) {
        const data = await res.json();
        setQuiz(data.questions || []);
      } else {
        alert("Please upload at least one source first!");
      }
    } finally {
      setLoadingQuiz(false);
    }
  };

  return (
    <div className="flex h-screen bg-slate-950 text-slate-100 font-sans">
      {/* LEFT SIDEBAR: KNOWLEDGE SOURCES */}
      <aside className="w-80 border-r border-slate-800 bg-slate-900/60 flex flex-col">
        <div className="p-5 border-b border-slate-800 flex items-center gap-2.5">
          <div className="p-2 bg-indigo-600 rounded-lg">
            <BookOpen className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="font-bold text-base tracking-tight">SynthAI Studio</h1>
            <p className="text-xs text-slate-400">Hybrid RAG Research Engine</p>
          </div>
        </div>

        <div className="p-4 space-y-2.5">
          <label className="flex items-center justify-center gap-2 w-full py-2.5 px-4 bg-indigo-600 hover:bg-indigo-500 transition rounded-lg font-medium text-sm cursor-pointer shadow-lg shadow-indigo-950/50">
            {uploading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Upload className="w-4 h-4" />}
            <span>{uploading ? "Indexing..." : "Upload PDF Document"}</span>
            <input type="file" accept=".pdf" onChange={handlePdfUpload} className="hidden" disabled={uploading} />
          </label>

          {/* Website Link Input */}
          <form onSubmit={handleAddUrl} className="flex gap-1.5">
            <input
              type="url"
              placeholder="https://article-link..."
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              className="flex-1 min-w-0 bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-2 text-xs focus:outline-none focus:border-indigo-500"
            />
            <button
              type="submit"
              disabled={uploading || !urlInput.trim()}
              title="Index Website URL"
              className="px-3 py-2 bg-slate-800 hover:bg-slate-700 disabled:opacity-40 border border-slate-700 rounded-lg text-xs font-medium flex items-center gap-1"
            >
              <Globe className="w-3.5 h-3.5 text-indigo-400" />
            </button>
          </form>

          <button
            onClick={() => setShowNoteModal(true)}
            className="flex items-center justify-center gap-2 w-full py-2 px-4 bg-slate-800 hover:bg-slate-700 transition rounded-lg font-medium text-sm text-slate-200 border border-slate-700"
          >
            <Plus className="w-4 h-4" />
            <span>Paste Article / Notes</span>
          </button>
        </div>

        <div className="px-4 py-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
          Indexed Sources ({sources.length})
        </div>

        <div className="flex-1 overflow-y-auto px-4 space-y-2 pb-4">
          {sources.length === 0 ? (
            <div className="text-center py-10 px-4 border border-dashed border-slate-800 rounded-xl text-slate-500 text-xs">
              No sources indexed yet. Upload a PDF, add a website URL, or paste notes.
            </div>
          ) : (
            sources.map((src, i) => (
              <div
                key={i}
                className="p-3 rounded-lg bg-slate-800/60 border border-slate-700/60 flex items-start gap-2.5 group"
              >
                <FileText className="w-4 h-4 text-indigo-400 shrink-0 mt-0.5" />
                <div className="min-w-0 flex-1">
                  <p className="text-sm font-medium text-slate-200 truncate" title={src.name}>
                    {src.name}
                  </p>
                  <p className="text-xs text-emerald-400 flex items-center gap-1 mt-0.5">
                    <CheckCircle2 className="w-3 h-3" /> {src.chunks} vector chunks
                  </p>
                </div>
                <button
                  onClick={() => handleDeleteSource(src.name)}
                  title="Delete source"
                  className="text-slate-500 hover:text-rose-400 transition p-1"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))
          )}
        </div>
      </aside>

      {/* CENTER WORKSPACE */}
      <main className="flex-1 flex flex-col min-w-0">
        <header className="h-14 border-b border-slate-800 px-6 flex items-center justify-between bg-slate-900/40">
          <div className="flex gap-2">
            <button
              onClick={() => setActiveTab("chat")}
              className={`px-3.5 py-1.5 rounded-lg text-sm font-medium flex items-center gap-2 transition ${
                activeTab === "chat"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white hover:bg-slate-800"
              }`}
            >
              <Sparkles className="w-4 h-4" /> Grounded Chat
            </button>
            <button
              onClick={() => {
                setActiveTab("map");
                if (!conceptMap) handleGenerateMap();
              }}
              className={`px-3.5 py-1.5 rounded-lg text-sm font-medium flex items-center gap-2 transition ${
                activeTab === "map"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white hover:bg-slate-800"
              }`}
            >
              <Network className="w-4 h-4" /> Concept Map
            </button>
            <button
              onClick={() => {
                setActiveTab("quiz");
                if (quiz.length === 0) handleGenerateQuiz();
              }}
              className={`px-3.5 py-1.5 rounded-lg text-sm font-medium flex items-center gap-2 transition ${
                activeTab === "quiz"
                  ? "bg-indigo-600 text-white"
                  : "text-slate-400 hover:text-white hover:bg-slate-800"
              }`}
            >
              <HelpCircle className="w-4 h-4" /> Adaptive Quiz
            </button>
          </div>
        </header>

        {/* TAB 1: GROUNDED CHAT */}
        {activeTab === "chat" && (
          <>
            <div className="flex-1 overflow-y-auto p-6 space-y-6">
              {messages.length === 0 && (
                <div className="h-full flex flex-col items-center justify-center text-center max-w-md mx-auto">
                  <div className="p-3 bg-indigo-500/10 border border-indigo-500/20 rounded-2xl mb-4">
                    <Sparkles className="w-8 h-8 text-indigo-400" />
                  </div>
                  <h2 className="text-xl font-semibold text-slate-100">Ask Anything About Your Sources</h2>
                  <p className="text-sm text-slate-400 mt-2">
                    Powered by Hybrid Search (Semantic Vectors + BM25 Keyword Matching) with exact source citations.
                  </p>
                </div>
              )}

              {messages.map((msg, idx) => (
                <div
                  key={idx}
                  className={`flex flex-col ${msg.role === "user" ? "items-end" : "items-start"}`}
                >
                  <div
                    className={`max-w-2xl rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-wrap ${
                      msg.role === "user"
                        ? "bg-indigo-600 text-white"
                        : "bg-slate-800/90 border border-slate-700 text-slate-200"
                    }`}
                  >
                    {msg.content}
                  </div>

                  {msg.evaluation && (
                    <div
                      title={msg.evaluation.reason}
                      className={`mt-2 inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs border ${
                        msg.evaluation.score >= 85
                          ? "bg-emerald-500/10 border-emerald-500/40 text-emerald-300"
                          : "bg-amber-500/10 border-amber-500/40 text-amber-300"
                      }`}
                    >
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      <span className="font-semibold">
                        {msg.evaluation.score}% {msg.evaluation.verdict}
                      </span>
                      <span className="text-slate-400 hidden sm:inline">
                        — {msg.evaluation.reason}
                      </span>
                    </div>
                  )}

                  {msg.citations && msg.citations.length > 0 && (
                    <div className="flex flex-wrap gap-2 mt-2 max-w-2xl">
                      {msg.citations.map((cit, cIdx) => (
                        <button
                          key={cIdx}
                          onClick={() => setSelectedCitation(cit)}
                          className={`text-xs px-2.5 py-1 rounded-md border transition flex items-center gap-1.5 ${
                            selectedCitation?.chunk_id === cit.chunk_id
                              ? "bg-indigo-500/20 border-indigo-400 text-indigo-200"
                              : "bg-slate-900 border-slate-700 text-slate-400 hover:border-slate-500"
                          }`}
                        >
                          <span className="font-bold text-indigo-400">[{cIdx + 1}]</span>
                          <span className="truncate max-w-[140px]">{cit.source_name}</span>
                          <span className="text-slate-500">p.{cit.page_number}</span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ))}

              {loadingChat && (
                <div className="flex items-center gap-2 text-sm text-slate-400">
                  <Loader2 className="w-4 h-4 animate-spin text-indigo-400" />
                  <span>Running hybrid search & synthesizing grounded answer...</span>
                </div>
              )}
            </div>

            <form onSubmit={handleSendMessage} className="p-4 border-t border-slate-800 bg-slate-900/40">
              <div className="max-w-3xl mx-auto flex gap-2">
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Ask a question across your PDFs, links, and notes..."
                  className="flex-1 bg-slate-900 border border-slate-700 rounded-xl px-4 py-3 text-sm focus:outline-none focus:border-indigo-500"
                />
                <button
                  type="submit"
                  disabled={loadingChat}
                  className="px-5 py-3 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 rounded-xl font-medium text-sm flex items-center gap-2 transition"
                >
                  <Send className="w-4 h-4" />
                </button>
              </div>
            </form>
          </>
        )}

        {/* TAB 2: CONCEPT MAP */}
        {activeTab === "map" && (
          <div className="flex-1 overflow-y-auto p-6">
            <div className="max-w-4xl mx-auto">
              <div className="flex items-center justify-between mb-6">
                <div>
                  <h2 className="text-lg font-bold">
                    {conceptMap ? conceptMap.topic : "Knowledge Concept Map"}
                  </h2>
                  <p className="text-xs text-slate-400">
                    Structured entity & relationship extraction powered by Gemini JSON Schema
                  </p>
                </div>
                <button
                  onClick={handleGenerateMap}
                  disabled={loadingMap}
                  className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 rounded-lg text-xs font-medium flex items-center gap-2"
                >
                  {loadingMap && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  Regenerate Map
                </button>
              </div>

              {loadingMap ? (
                <div className="py-20 text-center text-slate-400 flex flex-col items-center gap-3">
                  <Loader2 className="w-6 h-6 animate-spin text-indigo-400" />
                  <p className="text-sm">Extracting core concepts and semantic links...</p>
                </div>
              ) : conceptMap ? (
                <div className="space-y-6">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {conceptMap.nodes.map((node) => (
                      <div
                        key={node.id}
                        className="p-4 rounded-xl bg-slate-900 border border-slate-800 hover:border-indigo-500/50 transition"
                      >
                        <div className="text-xs font-mono text-indigo-400 mb-1">#{node.id}</div>
                        <h3 className="font-semibold text-slate-100">{node.label}</h3>
                        <p className="text-xs text-slate-400 mt-1.5 leading-relaxed">{node.summary}</p>
                      </div>
                    ))}
                  </div>

                  <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
                      Concept Relationships
                    </h4>
                    <div className="space-y-2">
                      {conceptMap.edges.map((edge, i) => (
                        <div key={i} className="text-xs flex items-center gap-2 text-slate-300">
                          <span className="px-2 py-0.5 rounded bg-slate-800 font-mono text-indigo-300">
                            {edge.source}
                          </span>
                          <span className="text-slate-500">→ {edge.relation} →</span>
                          <span className="px-2 py-0.5 rounded bg-slate-800 font-mono text-emerald-300">
                            {edge.target}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              ) : null}
            </div>
          </div>
        )}

        {/* TAB 3: ADAPTIVE QUIZ */}
        {activeTab === "quiz" && (
          <div className="flex-1 overflow-y-auto p-6">
            <div className="max-w-2xl mx-auto space-y-6">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-lg font-bold">Active Recall Quiz</h2>
                  <p className="text-xs text-slate-400">Auto-generated from your indexed documents</p>
                </div>
                <button
                  onClick={handleGenerateQuiz}
                  disabled={loadingQuiz}
                  className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 rounded-lg text-xs font-medium flex items-center gap-2"
                >
                  {loadingQuiz && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  New Questions
                </button>
              </div>

              {loadingQuiz ? (
                <div className="py-20 text-center text-slate-400 flex flex-col items-center gap-3">
                  <Loader2 className="w-6 h-6 animate-spin text-indigo-400" />
                  <p className="text-sm">Generating comprehension questions...</p>
                </div>
              ) : (
                quiz.map((q, qIdx) => {
                  const chosen = selectedAnswers[qIdx];
                  const answered = chosen !== undefined;
                  return (
                    <div key={qIdx} className="p-5 rounded-xl bg-slate-900 border border-slate-800 space-y-3">
                      <p className="font-medium text-sm text-slate-100">
                        {qIdx + 1}. {q.question}
                      </p>
                      <div className="space-y-2">
                        {q.options.map((opt, oIdx) => {
                          let style = "bg-slate-800/70 border-slate-700 hover:border-slate-500";
                          if (answered) {
                            if (oIdx === q.correct_index) {
                              style = "bg-emerald-500/20 border-emerald-500 text-emerald-200";
                            } else if (oIdx === chosen) {
                              style = "bg-rose-500/20 border-rose-500 text-rose-200";
                            }
                          }
                          return (
                            <button
                              key={oIdx}
                              onClick={() =>
                                setSelectedAnswers((prev) => ({ ...prev, [qIdx]: oIdx }))
                              }
                              className={`w-full text-left px-3.5 py-2.5 rounded-lg border text-xs transition ${style}`}
                            >
                              {opt}
                            </button>
                          );
                        })}
                      </div>
                      {answered && (
                        <p className="text-xs text-slate-400 pt-2 border-t border-slate-800">
                          <span className="font-semibold text-indigo-400">Explanation: </span>
                          {q.explanation}
                        </p>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </div>
        )}
      </main>

      {/* RIGHT INSPECTOR PANEL: HYBRID SEARCH EVIDENCE */}
      <aside className="w-80 border-l border-slate-800 bg-slate-900/40 p-5 flex flex-col">
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
          Hybrid Evidence Inspector
        </h3>
        {selectedCitation ? (
          <div className="p-4 rounded-xl bg-slate-900 border border-slate-800 space-y-3">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-indigo-400 truncate">
                {selectedCitation.source_name}
              </span>
              <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                Page {selectedCitation.page_number}
              </span>
            </div>
            <div className="flex gap-3 text-xs font-mono">
              <span className="text-emerald-400">
                Meaning: {(selectedCitation.score * 100).toFixed(1)}%
              </span>
              {selectedCitation.bm25_score !== undefined && (
                <span className="text-amber-400">
                  Keyword: {selectedCitation.bm25_score}
                </span>
              )}
            </div>
            <p className="text-xs text-slate-300 leading-relaxed bg-slate-950/60 p-3 rounded-lg border border-slate-800/80 max-h-[65vh] overflow-y-auto">
              "{selectedCitation.text}"
            </p>
          </div>
        ) : (
          <div className="text-xs text-slate-500 border border-dashed border-slate-800 rounded-xl p-6 text-center">
            Click any citation badge <span className="text-indigo-400 font-semibold">[1]</span> to inspect the exact retrieved passage, Meaning score, and Keyword score.
          </div>
        )}
      </aside>

      {/* MODAL FOR PASTING NOTES / ARTICLES */}
      {showNoteModal && (
        <div className="fixed inset-0 bg-black/70 flex items-center justify-center p-4 z-50">
          <form
            onSubmit={handleAddNote}
            className="bg-slate-900 border border-slate-700 rounded-2xl max-w-lg w-full p-6 space-y-4"
          >
            <h3 className="font-bold text-base">Add Text or Article Notes</h3>
            <input
              type="text"
              required
              placeholder="Source Title (e.g., Transformer Paper Notes)"
              value={noteTitle}
              onChange={(e) => setNoteTitle(e.target.value)}
              className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm"
            />
            <textarea
              required
              rows={6}
              placeholder="Paste any text, research notes, or article content here..."
              value={noteContent}
              onChange={(e) => setNoteContent(e.target.value)}
              className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm"
            />
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowNoteModal(false)}
                className="px-4 py-2 text-xs text-slate-400 hover:text-white"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={uploading}
                className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 rounded-lg text-xs font-medium"
              >
                {uploading ? "Indexing..." : "Index Source"}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}