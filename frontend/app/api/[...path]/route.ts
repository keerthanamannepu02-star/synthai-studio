import { NextRequest, NextResponse } from "next/server";
import { GoogleGenAI, Type } from "@google/genai";
import fs from "fs";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY || "" });
const LLM_MODEL = "gemini-3.5-flash-lite";
const EMBED_MODEL = "gemini-embedding-001";
const STORE_PATH = "/tmp/synthai_chunks.json";

interface Chunk {
  chunk_id: string;
  source_name: string;
  page_number: number;
  chunk_index: number;
  text: string;
  vector: number[];
}

function loadStore(): Chunk[] {
  try {
    if (fs.existsSync(STORE_PATH)) {
      return JSON.parse(fs.readFileSync(STORE_PATH, "utf-8"));
    }
  } catch {}
  return [];
}

function saveStore(chunks: Chunk[]) {
  try {
    fs.writeFileSync(STORE_PATH, JSON.stringify(chunks));
  } catch {}
}

function chunkText(sourceName: string, rawText: string, pageNum = 1) {
  const clean = rawText.replace(/`/g, "₹").replace(/\s+/g, " ").trim();
  const pieces: { source_name: string; page_number: number; chunk_index: number; text: string }[] = [];
  let start = 0;
  let idx = 0;
  while (start < clean.length && pieces.length < 60) {
    const end = Math.min(start + 800, clean.length);
    const slice = clean.slice(start, end).trim();
    if (slice.length > 30) {
      pieces.push({ source_name: sourceName, page_number: pageNum, chunk_index: idx++, text: slice });
    }
    if (end === clean.length) break;
    start += 650;
  }
  return pieces;
}

async function embedTexts(texts: string[]): Promise<number[][]> {
  const vectors: number[][] = [];
  for (let i = 0; i < texts.length; i += 20) {
    const batch = texts.slice(i, i + 20);
    const res = await ai.models.embedContent({
      model: EMBED_MODEL,
      contents: batch,
      config: { outputDimensionality: 768 },
    });
    for (const emb of res.embeddings || []) {
      vectors.push(emb.values || []);
    }
  }
  return vectors;
}

function cosineSim(a: number[], b: number[]): number {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return na && nb ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0;
}

function bm25Score(query: string, doc: string, allDocs: string[]): number {
  const qTerms = query.toLowerCase().split(/\W+/).filter((w) => w.length > 2);
  const dTokens = doc.toLowerCase().split(/\W+/);
  const avgLen = allDocs.reduce((s, d) => s + d.split(/\W+/).length, 0) / Math.max(allDocs.length, 1);
  let score = 0;
  for (const term of qTerms) {
    const tf = dTokens.filter((t) => t === term).length;
    if (!tf) continue;
    const df = allDocs.filter((d) => d.toLowerCase().includes(term)).length;
    const idf = Math.log(1 + (allDocs.length - df + 0.5) / (df + 0.5));
    score += idf * ((tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * (dTokens.length / Math.max(avgLen, 1)))));
  }
  return score;
}

async function hybridSearch(query: string, topK = 5) {
  const chunks = loadStore();
  if (!chunks.length) return [];
  const [qVec] = await embedTexts([query]);
  const allTexts = chunks.map((c) => c.text);

  const scored = chunks.map((c) => ({
    ...c,
    vector_score: cosineSim(qVec, c.vector),
    bm25_score: bm25Score(query, c.text, allTexts),
  }));

  const byVec = [...scored].sort((a, b) => b.vector_score - a.vector_score);
  const byBm25 = [...scored].sort((a, b) => b.bm25_score - a.bm25_score);

  const rrfMap = new Map<string, number>();
  byVec.forEach((c, rank) => rrfMap.set(c.chunk_id, (rrfMap.get(c.chunk_id) || 0) + 1 / (60 + rank + 1)));
  byBm25.forEach((c, rank) => {
    if (c.bm25_score > 0) rrfMap.set(c.chunk_id, (rrfMap.get(c.chunk_id) || 0) + 1 / (60 + rank + 1));
  });

  return scored
    .map((c) => ({
      chunk_id: c.chunk_id,
      source_name: c.source_name,
      page_number: c.page_number,
      chunk_index: c.chunk_index,
      text: c.text,
      score: Number((rrfMap.get(c.chunk_id) || 0).toFixed(4)),
      vector_score: Number(c.vector_score.toFixed(4)),
      bm25_score: Number(c.bm25_score.toFixed(4)),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
}

export async function GET(req: NextRequest, { params }: { params: Promise<{ path: string[] }> }) {
  const { path } = await params;
  const route = path.join("/");

  if (route === "health") {
    return NextResponse.json({ status: "ok", model: LLM_MODEL });
  }
  if (route === "sources") {
    const chunks = loadStore();
    const counts = new Map<string, number>();
    for (const c of chunks) counts.set(c.source_name, (counts.get(c.source_name) || 0) + 1);
    return NextResponse.json({
      sources: Array.from(counts.entries()).map(([name, chunks]) => ({ name, chunks })),
    });
  }
  return NextResponse.json({ detail: "Not found" }, { status: 404 });
}

export async function DELETE(req: NextRequest, { params }: { params: Promise<{ path: string[] }> }) {
  const { path } = await params;
  if (path[0] === "sources" && path[1]) {
    const target = decodeURIComponent(path.slice(1).join("/"));
    const remaining = loadStore().filter((c) => c.source_name !== target);
    saveStore(remaining);
    return NextResponse.json({ status: "deleted", source: target });
  }
  return NextResponse.json({ detail: "Not found" }, { status: 404 });
}

export async function POST(req: NextRequest, { params }: { params: Promise<{ path: string[] }> }) {
  try {
    const { path } = await params;
    const route = path.join("/");

    if (route === "ingest/text") {
      const { title, text } = await req.json();
      const rawChunks = chunkText(title || "Pasted Note", text || "");
      const vectors = await embedTexts(rawChunks.map((c) => c.text));
      const store = loadStore();
      rawChunks.forEach((c, i) => store.push({ ...c, chunk_id: crypto.randomUUID(), vector: vectors[i] }));
      saveStore(store);
      return NextResponse.json({ source_name: title || "Pasted Note", chunks_indexed: rawChunks.length });
    }

    if (route === "ingest/url") {
      const { url } = await req.json();
      const pageRes = await fetch(url, { headers: { "User-Agent": "Mozilla/5.0" } });
      const html = await pageRes.text();
      const titleMatch = html.match(/<title[^>]*>([^<]+)<\/title>/i);
      const cleanTitle = (titleMatch ? titleMatch[1].trim() : url).slice(0, 60);
      const plain = html
        .replace(/<script[\s\S]*?<\/script>/gi, " ")
        .replace(/<style[\s\S]*?<\/style>/gi, " ")
        .replace(/<[^>]+>/g, " ");
      const rawChunks = chunkText(cleanTitle, plain);
      const vectors = await embedTexts(rawChunks.map((c) => c.text));
      const store = loadStore();
      rawChunks.forEach((c, i) => store.push({ ...c, chunk_id: crypto.randomUUID(), vector: vectors[i] }));
      saveStore(store);
      return NextResponse.json({ source_name: cleanTitle, chunks_indexed: rawChunks.length });
    }

    if (route === "ingest/pdf") {
      const formData = await req.formData();
      const file = formData.get("file") as File;
      if (!file) return NextResponse.json({ detail: "No file uploaded" }, { status: 400 });
      const base64 = Buffer.from(await file.arrayBuffer()).toString("base64");
      const extractRes = await ai.models.generateContent({
        model: LLM_MODEL,
        contents: [
          { inlineData: { data: base64, mimeType: "application/pdf" } },
          "Extract all text from this PDF accurately, preserving numbers and tables.",
        ],
      });
      const rawChunks = chunkText(file.name, extractRes.text || "");
      const vectors = await embedTexts(rawChunks.map((c) => c.text));
      const store = loadStore();
      rawChunks.forEach((c, i) => store.push({ ...c, chunk_id: crypto.randomUUID(), vector: vectors[i] }));
      saveStore(store);
      return NextResponse.json({ source_name: file.name, chunks_indexed: rawChunks.length });
    }

    if (route === "chat") {
      const { question, top_k = 5 } = await req.json();
      const hits = await hybridSearch(question, top_k);
      if (!hits.length) {
        return NextResponse.json({
          answer: "No sources indexed yet. Please upload a PDF, link, or note first!",
          citations: [],
          evaluation: null,
        });
      }
      const contextStr = hits
        .map((h, i) => `[${i + 1}] Source: ${h.source_name} (Page ${h.page_number})\n${h.text}`)
        .join("\n\n");

      const writerRes = await ai.models.generateContent({
        model: LLM_MODEL,
        contents: `Answer using ONLY the numbered sources below. Cite inline using [1], [2], etc. If the sources do not cover the question, state that clearly.\n\nSOURCES:\n${contextStr}\n\nQUESTION:\n${question}`,
        config: { temperature: 0.2 },
      });
      const answerText = writerRes.text || "";

      const judgeRes = await ai.models.generateContent({
        model: LLM_MODEL,
        contents: `Compare the AI ANSWER against the SOURCE PASSAGES. Score 0 to 100 how faithfully the answer sticks ONLY to facts in the sources.\n\nSOURCE PASSAGES:\n${contextStr}\n\nAI ANSWER:\n${answerText}`,
        config: {
          temperature: 0.0,
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              score: { type: Type.INTEGER },
              verdict: { type: Type.STRING },
              reason: { type: Type.STRING },
            },
            required: ["score", "verdict", "reason"],
          },
        },
      });

      return NextResponse.json({
        answer: answerText,
        citations: hits,
        evaluation: JSON.parse(judgeRes.text || "{}"),
      });
    }

    if (route === "synthesize/concept-map") {
      const hits = await hybridSearch("main concepts architecture workflow", 8);
      if (!hits.length) return NextResponse.json({ detail: "Upload a source first" }, { status: 400 });
      const contextStr = hits.map((h) => h.text).join("\n\n");
      const res = await ai.models.generateContent({
        model: LLM_MODEL,
        contents: `Extract 5 key concepts and their relationships from this text:\n\n${contextStr}`,
        config: {
          temperature: 0.2,
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              nodes: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    id: { type: Type.STRING },
                    label: { type: Type.STRING },
                    summary: { type: Type.STRING },
                  },
                  required: ["id", "label", "summary"],
                },
              },
              edges: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    source: { type: Type.STRING },
                    target: { type: Type.STRING },
                    relation: { type: Type.STRING },
                  },
                  required: ["source", "target", "relation"],
                },
              },
            },
            required: ["nodes", "edges"],
          },
        },
      });
      return NextResponse.json(JSON.parse(res.text || '{"nodes":[],"edges":[]}'));
    }

    if (route === "synthesize/quiz") {
      const hits = await hybridSearch("key concepts and facts", 8);
      if (!hits.length) return NextResponse.json({ detail: "Upload a source first" }, { status: 400 });
      const contextStr = hits.map((h) => h.text).join("\n\n");
      const res = await ai.models.generateContent({
        model: LLM_MODEL,
        contents: `Generate 3 multiple-choice active-recall questions based strictly on this text:\n\n${contextStr}`,
        config: {
          temperature: 0.3,
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              questions: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    question: { type: Type.STRING },
                    options: { type: Type.ARRAY, items: { type: Type.STRING } },
                    correct_index: { type: Type.INTEGER },
                    explanation: { type: Type.STRING },
                  },
                  required: ["question", "options", "correct_index", "explanation"],
                },
              },
            },
            required: ["questions"],
          },
        },
      });
      return NextResponse.json(JSON.parse(res.text || '{"questions":[]}'));
    }

    return NextResponse.json({ detail: "Unknown route" }, { status: 404 });
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : "Server error";
    return NextResponse.json({ detail: message }, { status: 500 });
  }
}