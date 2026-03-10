import os
import time
import threading
import ollama

from flask import Flask, request, jsonify, render_template_string
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.tools.tavily_search import TavilySearchResults

# ── API KEY ──
load_dotenv()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "ENTER_YOUR_TAVILY_API_KEY")
os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

app = Flask(__name__)

# ── OLLAMA CHECK ──
def check_ollama():
    try:
        ollama.list()
        return True
    except Exception:
        return False

for _ in range(3):
    if check_ollama():
        break
    print("Waiting for Ollama server...")
    time.sleep(5)

# ── VECTOR STORE ──
def create_vectorstore(query):
    try:
        search = TavilySearchResults(max_results=5)
        results = search.invoke(query)
        docs = [r["content"] for r in results if "content" in r]
        if not docs:
            return None
        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        chunks = splitter.create_documents(docs)
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)
        return vectorstore
    except Exception as e:
        print(f"VectorStore error: {e}")
        return None

# ── LLAMA3 ANSWER ──
def llama_answer(question, context):
    prompt = f"""Answer the question using the context below.
Context:
{context}

Question:
{question}

Answer:"""
    try:
        response = ollama.chat(
            model="llama3",
            messages=[{"role": "user", "content": prompt}]
        )
        return response["message"]["content"]
    except Exception as e:
        return f"Error calling llama3: {e}"

# ── RAG FUNCTION ──
def rag_chat(question):
    if not question.strip():
        return "Please enter a valid question."
    vectorstore = create_vectorstore(question)
    if vectorstore is None:
        return "No relevant information found. Please try a different question."
    retriever = vectorstore.as_retriever()
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    return llama_answer(question, context)

# ══════════════════════════════════════
# HTML TEMPLATE
# ══════════════════════════════════════
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>🤖 AI Course FAQ Assistant</title>
<link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Sora:wght@300;400;500;600&display=swap" rel="stylesheet"/>
<style>
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

body {
  background: #050510;
  font-family: 'Sora', sans-serif;
  min-height: 100vh;
  overflow-x: hidden;
  color: #fff;
}

/* ── ANIMATED BG ── */
.bg {
  position: fixed; inset: 0; z-index: 0;
  background:
    radial-gradient(ellipse at 20% 50%, rgba(99,0,255,0.15) 0%, transparent 60%),
    radial-gradient(ellipse at 80% 20%, rgba(0,200,255,0.1) 0%, transparent 60%),
    radial-gradient(ellipse at 60% 80%, rgba(255,0,128,0.08) 0%, transparent 60%);
}
.grid-lines {
  position: fixed; inset: 0; z-index: 0;
  background-image:
    linear-gradient(rgba(99,0,255,0.06) 1px, transparent 1px),
    linear-gradient(90deg, rgba(99,0,255,0.06) 1px, transparent 1px);
  background-size: 50px 50px;
  animation: gridMove 20s linear infinite;
}
@keyframes gridMove {
  from { transform: translateY(0); }
  to   { transform: translateY(50px); }
}

/* ── LAYOUT ── */
.container {
  position: relative; z-index: 1;
  max-width: 1100px; margin: 0 auto;
  padding: 30px 20px;
  opacity: 0;
  animation: pageIn 0.8s ease forwards;
}
@keyframes pageIn { from{opacity:0;transform:translateY(20px)} to{opacity:1;transform:translateY(0)} }

/* ── HEADER ── */
.header { text-align: center; margin-bottom: 40px; }
.header h1 {
  font-family: 'Orbitron', sans-serif;
  font-size: clamp(22px, 4vw, 36px);
  font-weight: 900;
  background: linear-gradient(135deg, #a855f7, #06b6d4, #ec4899);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  background-clip: text;
  margin-bottom: 8px;
  letter-spacing: 1px;
}
.header p {
  font-size: 14px; color: rgba(255,255,255,0.4);
}

/* ── MAIN GRID ── */
.main-grid {
  display: grid;
  grid-template-columns: 1fr 340px;
  gap: 24px;
  align-items: start;
}
@media(max-width:768px){ .main-grid{ grid-template-columns:1fr; } }

/* ── LEFT PANEL ── */
.left-panel { display: flex; flex-direction: column; gap: 16px; }

.input-card {
  background: rgba(255,255,255,0.03);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 16px; padding: 20px;
  backdrop-filter: blur(10px);
}
.input-label {
  font-size: 11px; font-weight: 600;
  color: #a855f7; letter-spacing: 0.1em;
  text-transform: uppercase; margin-bottom: 10px;
}
textarea#questionInput {
  width: 100%;
  background: rgba(255,255,255,0.04);
  border: 1px solid rgba(255,255,255,0.1);
  border-radius: 10px; padding: 14px;
  color: #fff; font-family: 'Sora', sans-serif;
  font-size: 14px; resize: none; height: 100px;
  outline: none;
  transition: border-color 0.2s, box-shadow 0.2s;
}
textarea#questionInput:focus {
  border-color: #a855f7;
  box-shadow: 0 0 0 3px rgba(168,85,247,0.15);
}
textarea#questionInput::placeholder { color: rgba(255,255,255,0.2); }

.ask-btn {
  width: 100%; padding: 14px;
  background: linear-gradient(135deg, #7c3aed, #2563eb);
  border: none; border-radius: 10px;
  color: #fff; font-family: 'Sora', sans-serif;
  font-size: 15px; font-weight: 600;
  cursor: pointer; margin-top: 12px;
  transition: all 0.2s;
  display: flex; align-items: center; justify-content: center; gap: 8px;
}
.ask-btn:hover { transform: translateY(-2px); box-shadow: 0 8px 24px rgba(124,58,237,0.4); }
.ask-btn:active { transform: translateY(0); }
.ask-btn:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

/* ── ANSWER CARD ── */
.answer-card {
  background: rgba(255,255,255,0.03);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 16px; padding: 20px;
  backdrop-filter: blur(10px);
  min-height: 200px;
  display: none;
  animation: fadeUp 0.4s ease;
}
.answer-card.show { display: block; }
@keyframes fadeUp { from{opacity:0;transform:translateY(10px)} to{opacity:1;transform:translateY(0)} }

.answer-label {
  font-size: 11px; font-weight: 600;
  color: #06b6d4; letter-spacing: 0.1em;
  text-transform: uppercase; margin-bottom: 12px;
  display: flex; align-items: center; gap: 8px;
}
.answer-text {
  font-size: 14px; line-height: 1.8;
  color: rgba(255,255,255,0.85);
  white-space: pre-wrap;
}

/* voice btn */
.voice-btn {
  margin-top: 14px;
  background: rgba(6,182,212,0.1);
  border: 1px solid rgba(6,182,212,0.3);
  border-radius: 8px; padding: 8px 16px;
  color: #06b6d4; font-family: 'Sora', sans-serif;
  font-size: 13px; cursor: pointer;
  transition: all 0.2s;
  display: inline-flex; align-items: center; gap: 6px;
}
.voice-btn:hover { background: rgba(6,182,212,0.2); }

/* ── RIGHT PANEL — ROBOT ── */
.robot-panel {
  display: flex; flex-direction: column;
  align-items: center; gap: 16px;
  position: sticky; top: 20px;
}

.robot-wrap {
  position: relative;
  width: 280px; height: 320px;
}

/* Robot SVG Animation */
.robot-svg { width: 100%; height: 100%; }

/* Robot body parts */
.robot-head {
  animation: headBob 3s ease-in-out infinite;
  transform-origin: center bottom;
}
@keyframes headBob {
  0%,100% { transform: translateY(0); }
  50%      { transform: translateY(-6px); }
}

.robot-eye-left, .robot-eye-right {
  animation: blink 4s infinite;
}
@keyframes blink {
  0%,90%,100% { transform: scaleY(1); }
  95%         { transform: scaleY(0.1); }
}

/* Mouth lipsync */
.robot-mouth {
  transition: d 0.1s;
}
.mouth-closed { d: path("M 130 195 Q 150 200 170 195"); }
.mouth-open-sm { d: path("M 125 192 Q 150 210 175 192"); }
.mouth-open-md { d: path("M 122 190 Q 150 215 178 190"); }
.mouth-open-lg { d: path("M 120 188 Q 150 220 180 188"); }

/* Antenna light */
.antenna-light {
  animation: antennaPulse 1.5s ease-in-out infinite;
}
@keyframes antennaPulse {
  0%,100% { opacity: 1; r: 6; }
  50%     { opacity: 0.4; r: 8; }
}

/* Glow rings */
.glow-ring {
  position: absolute;
  border-radius: 50%;
  border: 2px solid rgba(168,85,247,0.3);
  animation: ringPulse 2s ease-out infinite;
}
.glow-ring:nth-child(2) { animation-delay: 0.6s; }
.glow-ring:nth-child(3) { animation-delay: 1.2s; }
@keyframes ringPulse {
  0%   { width:80px; height:80px; top:110px; left:100px; opacity:0.8; }
  100% { width:200px; height:200px; top:50px; left:40px; opacity:0; }
}

/* Talking state */
.robot-wrap.talking .robot-head { animation: headTalk 0.3s ease-in-out infinite alternate; }
@keyframes headTalk { from{transform:translateY(0) rotate(-1deg)} to{transform:translateY(-4px) rotate(1deg)} }

/* Status badge */
.status-badge {
  background: rgba(255,255,255,0.05);
  border: 1px solid rgba(255,255,255,0.1);
  border-radius: 999px; padding: 6px 16px;
  font-size: 12px; color: rgba(255,255,255,0.5);
  display: flex; align-items: center; gap: 6px;
}
.status-dot {
  width: 8px; height: 8px; border-radius: 50%;
  background: #22c55e;
  animation: statusPulse 2s infinite;
}
@keyframes statusPulse { 0%,100%{opacity:1} 50%{opacity:0.3} }

/* Loading dots */
.loading-dots {
  display: none; align-items: center; gap: 5px;
  padding: 20px 0;
}
.loading-dots.show { display: flex; }
.loading-dots span {
  width: 8px; height: 8px; border-radius: 50%;
  background: #a855f7;
  animation: dotBounce 1.2s infinite ease-in-out;
}
.loading-dots span:nth-child(2) { animation-delay: 0.2s; }
.loading-dots span:nth-child(3) { animation-delay: 0.4s; }
@keyframes dotBounce { 0%,80%,100%{transform:scale(0.6);opacity:0.3} 40%{transform:scale(1);opacity:1} }

/* Suggestions */
.suggestions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 4px; }
.sug-pill {
  background: rgba(168,85,247,0.08);
  border: 1px solid rgba(168,85,247,0.2);
  border-radius: 999px; padding: 7px 14px;
  font-size: 12px; color: rgba(255,255,255,0.6);
  cursor: pointer; transition: all 0.2s;
  font-family: 'Sora', sans-serif;
}
.sug-pill:hover { background: rgba(168,85,247,0.2); color: #fff; transform: translateY(-1px); }
</style>
</head>
<body>

<div class="bg"></div>
<div class="grid-lines"></div>

<div class="container">

  <!-- HEADER -->
  <div class="header">
    <h1><span style="-webkit-text-fill-color:#a855f7;font-size:0.9em;">&#x1F916;</span> AI Course FAQ Assistant</h1>
    <p>Powered by RAG + LLaMA3 • Real-time Web Search • Local AI</p>
  </div>

  <!-- MAIN GRID -->
  <div class="main-grid">

    <!-- LEFT: INPUT + ANSWER -->
    <div class="left-panel">

      <!-- Input Card -->
      <div class="input-card">
        <div class="input-label">✦ Ask Your Question</div>
        <textarea id="questionInput" placeholder="Ask: What skills are required for Data Science?"></textarea>

        <!-- Suggestions -->
        <div class="suggestions" style="margin-top:10px;">
          <button class="sug-pill" onclick="useSuggestion(this)">Data Science skills?</button>
          <button class="sug-pill" onclick="useSuggestion(this)">Best AI courses 2026?</button>
          <button class="sug-pill" onclick="useSuggestion(this)">How to learn Python?</button>
          <button class="sug-pill" onclick="useSuggestion(this)">Machine Learning roadmap?</button>
        </div>

        <button class="ask-btn" id="askBtn" onclick="askQuestion()">
          <span>🚀</span> Ask AI Assistant
        </button>
      </div>

      <!-- Loading -->
      <div class="loading-dots" id="loadingDots">
        <span></span><span></span><span></span>
        <span style="margin-left:8px;font-size:13px;color:rgba(255,255,255,0.4)">
          Searching web & thinking...
        </span>
      </div>

      <!-- Answer Card -->
      <div class="answer-card" id="answerCard">
        <div class="answer-label">
          🤖 Answer
          <button class="voice-btn" onclick="speakAnswer()" id="voiceBtn">
            🔊 Read Aloud
          </button>
        </div>
        <div class="answer-text" id="answerText"></div>
      </div>

    </div>

    <!-- RIGHT: ROBOT -->
    <div class="robot-panel">
      <div class="robot-wrap" id="robotWrap">
        <!-- Glow rings -->
        <div class="glow-ring"></div>
        <div class="glow-ring"></div>
        <div class="glow-ring"></div>

        <!-- Robot SVG -->
        <svg class="robot-svg" viewBox="0 0 300 380" fill="none" xmlns="http://www.w3.org/2000/svg">
          <!-- Body glow -->
          <ellipse cx="150" cy="280" rx="80" ry="20" fill="rgba(168,85,247,0.2)"/>

          <!-- Legs -->
          <rect x="110" y="310" width="25" height="50" rx="12" fill="#1e1b4b" stroke="#4c1d95" stroke-width="2"/>
          <rect x="165" y="310" width="25" height="50" rx="12" fill="#1e1b4b" stroke="#4c1d95" stroke-width="2"/>
          <rect x="108" y="350" width="30" height="14" rx="7" fill="#312e81"/>
          <rect x="163" y="350" width="30" height="14" rx="7" fill="#312e81"/>

          <!-- Arms -->
          <rect x="48" y="155" width="22" height="80" rx="11" fill="#1e1b4b" stroke="#4c1d95" stroke-width="2"/>
          <rect x="230" y="155" width="22" height="80" rx="11" fill="#1e1b4b" stroke="#4c1d95" stroke-width="2"/>
          <ellipse cx="59" cy="242" rx="14" ry="14" fill="#312e81" stroke="#6d28d9" stroke-width="2"/>
          <ellipse cx="241" cy="242" rx="14" ry="14" fill="#312e81" stroke="#6d28d9" stroke-width="2"/>

          <!-- Body -->
          <rect x="72" y="150" width="156" height="165" rx="24" fill="#1e1b4b" stroke="#4c1d95" stroke-width="2"/>
          <!-- Body screen -->
          <rect x="90" y="168" width="120" height="80" rx="12" fill="#0f0a2a" stroke="#6d28d9" stroke-width="1.5"/>
          <!-- Screen content lines -->
          <line x1="100" y1="185" x2="200" y2="185" stroke="#a855f7" stroke-width="1.5" stroke-dasharray="4 2" opacity="0.6"/>
          <line x1="100" y1="198" x2="185" y2="198" stroke="#06b6d4" stroke-width="1.5" stroke-dasharray="4 2" opacity="0.6"/>
          <line x1="100" y1="211" x2="195" y2="211" stroke="#a855f7" stroke-width="1.5" stroke-dasharray="4 2" opacity="0.6"/>
          <line x1="100" y1="224" x2="170" y2="224" stroke="#06b6d4" stroke-width="1.5" stroke-dasharray="4 2" opacity="0.6"/>
          <!-- Body buttons -->
          <circle cx="105" cy="265" r="8" fill="#7c3aed" opacity="0.8"/>
          <circle cx="128" cy="265" r="8" fill="#0891b2" opacity="0.8"/>
          <circle cx="151" cy="265" r="8" fill="#ec4899" opacity="0.8"/>
          <circle cx="174" cy="265" r="6" fill="#22c55e" opacity="0.8"/>
          <circle cx="194" cy="265" r="6" fill="#f59e0b" opacity="0.8"/>

          <!-- Neck -->
          <rect x="128" y="133" width="44" height="22" rx="8" fill="#1e1b4b" stroke="#4c1d95" stroke-width="1.5"/>

          <!-- HEAD group -->
          <g class="robot-head">
            <!-- Head shape -->
            <rect x="82" y="48" width="136" height="92" rx="28" fill="#1e1b4b" stroke="#6d28d9" stroke-width="2.5"/>

            <!-- Ear left -->
            <rect x="68" y="70" width="18" height="36" rx="9" fill="#312e81" stroke="#6d28d9" stroke-width="1.5"/>
            <circle cx="77" cy="88" r="5" fill="#a855f7" opacity="0.8"/>
            <!-- Ear right -->
            <rect x="214" y="70" width="18" height="36" rx="9" fill="#312e81" stroke="#6d28d9" stroke-width="1.5"/>
            <circle cx="223" cy="88" r="5" fill="#a855f7" opacity="0.8"/>

            <!-- Eyes bg -->
            <rect x="96" y="68" width="42" height="36" rx="10" fill="#0f0a2a" stroke="#6d28d9" stroke-width="1.5"/>
            <rect x="162" y="68" width="42" height="36" rx="10" fill="#0f0a2a" stroke="#6d28d9" stroke-width="1.5"/>

            <!-- Eye left -->
            <g class="robot-eye-left" style="transform-origin:117px 86px">
              <circle cx="117" cy="86" r="13" fill="#1d4ed8"/>
              <circle cx="117" cy="86" r="8"  fill="#60a5fa"/>
              <circle cx="117" cy="86" r="4"  fill="#fff"/>
              <circle cx="120" cy="83" r="2"  fill="rgba(255,255,255,0.8)"/>
            </g>
            <!-- Eye right -->
            <g class="robot-eye-right" style="transform-origin:183px 86px">
              <circle cx="183" cy="86" r="13" fill="#1d4ed8"/>
              <circle cx="183" cy="86" r="8"  fill="#60a5fa"/>
              <circle cx="183" cy="86" r="4"  fill="#fff"/>
              <circle cx="186" cy="83" r="2"  fill="rgba(255,255,255,0.8)"/>
            </g>

            <!-- Mouth area -->
            <rect x="112" y="112" width="76" height="22" rx="11" fill="#0f0a2a" stroke="#6d28d9" stroke-width="1.5"/>
            <!-- Mouth path -->
            <path id="robotMouth" d="M 125 123 Q 150 123 175 123"
                  stroke="#a855f7" stroke-width="3" stroke-linecap="round" fill="none"/>

            <!-- Antenna -->
            <line x1="150" y1="48" x2="150" y2="22" stroke="#6d28d9" stroke-width="3" stroke-linecap="round"/>
            <circle class="antenna-light" cx="150" cy="14" r="6" fill="#a855f7"/>
            <circle cx="150" cy="14" r="10" fill="rgba(168,85,247,0.2)"/>
          </g>
        </svg>
      </div>

      <!-- Status -->
      <div class="status-badge" id="statusBadge">
        <div class="status-dot"></div>
        <span id="statusText">Ready to help!</span>
      </div>
    </div>

  </div>
</div>

<script>
let currentAnswer = '';
let lipSyncInterval = null;
let speechSynth = window.speechSynthesis;

// ── SUGGESTION PILLS ──
function useSuggestion(btn) {
  document.getElementById('questionInput').value = btn.textContent;
  askQuestion();
}

// ── ASK QUESTION ──
async function askQuestion() {
  const question = document.getElementById('questionInput').value.trim();
  if (!question) return;

  // UI state: loading
  document.getElementById('askBtn').disabled = true;
  document.getElementById('answerCard').classList.remove('show');
  document.getElementById('loadingDots').classList.add('show');
  setStatus('🔍 Searching the web...', '#f59e0b');
  robotThinking();

  try {
    const res = await fetch('/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question })
    });
    const data = await res.json();

    document.getElementById('loadingDots').classList.remove('show');

    if (data.error) {
      showAnswer('❌ ' + data.error);
    } else {
      currentAnswer = data.answer;
      showAnswer(data.answer);
      setStatus('✅ Answer ready!', '#22c55e');
      // Auto speak
      setTimeout(() => speakAnswer(), 500);
    }
  } catch(e) {
    document.getElementById('loadingDots').classList.remove('show');
    showAnswer('❌ Connection error. Is the server running?');
    setStatus('❌ Error', '#ef4444');
    robotIdle();
  }

  document.getElementById('askBtn').disabled = false;
}

function showAnswer(text) {
  const card = document.getElementById('answerCard');
  const el   = document.getElementById('answerText');
  el.textContent = '';
  card.classList.add('show');
  // Type effect
  let i = 0;
  function type() {
    if (i < text.length) {
      el.textContent += text[i++];
      setTimeout(type, 8);
    }
  }
  type();
}

// ── ROBOT STATES ──
function robotThinking() {
  const wrap = document.getElementById('robotWrap');
  wrap.classList.remove('talking');
  setMouth('thinking');
  setStatus('🧠 Thinking...', '#a855f7');
}

function robotTalking() {
  const wrap = document.getElementById('robotWrap');
  wrap.classList.add('talking');
  startLipSync();
}

function robotIdle() {
  const wrap = document.getElementById('robotWrap');
  wrap.classList.remove('talking');
  stopLipSync();
  setMouth('closed');
  setStatus('Ready to help!', '#22c55e');
}

// ── LIP SYNC ──
const mouthShapes = [
  'M 125 123 Q 150 123 175 123',           // closed
  'M 125 121 Q 150 130 175 121',           // small open
  'M 123 119 Q 150 135 177 119',           // medium open
  'M 121 117 Q 150 140 179 117',           // large open
];

function startLipSync() {
  const shapes = [0,1,2,3,2,1,0,1,3,2,0,1,2,0,3,1];
  let i = 0;
  lipSyncInterval = setInterval(() => {
    setMouthPath(mouthShapes[shapes[i % shapes.length]]);
    i++;
  }, 120);
}

function stopLipSync() {
  if (lipSyncInterval) { clearInterval(lipSyncInterval); lipSyncInterval = null; }
  setMouthPath(mouthShapes[0]);
}

function setMouth(state) {
  if (state === 'thinking') {
    setMouthPath('M 130 126 Q 150 120 170 126');
  } else {
    setMouthPath(mouthShapes[0]);
  }
}

function setMouthPath(d) {
  const mouth = document.getElementById('robotMouth');
  if (mouth) mouth.setAttribute('d', d);
}

// ── STATUS ──
function setStatus(text, color) {
  document.getElementById('statusText').textContent = text;
  document.querySelector('.status-dot').style.background = color;
}

// ── VOICE / TTS ──
function speakAnswer() {
  if (!currentAnswer) return;
  if (speechSynth.speaking) { speechSynth.cancel(); robotIdle(); return; }

  const utt = new SpeechSynthesisUtterance(currentAnswer);
  utt.rate  = 0.95;
  utt.pitch = 1.1;
  utt.lang  = 'en-US';

  // Pick a voice
  const voices = speechSynth.getVoices();
  const preferred = voices.find(v =>
    v.name.includes('Google') || v.name.includes('Natural') || v.name.includes('Samantha')
  );
  if (preferred) utt.voice = preferred;

  utt.onstart = () => {
    robotTalking();
    setStatus('🔊 Speaking...', '#06b6d4');
    document.getElementById('voiceBtn').textContent = '⏹ Stop';
  };
  utt.onend = () => {
    robotIdle();
    document.getElementById('voiceBtn').textContent = '🔊 Read Aloud';
  };
  utt.onerror = () => {
    robotIdle();
    document.getElementById('voiceBtn').textContent = '🔊 Read Aloud';
  };

  speechSynth.speak(utt);
}

// ── KEYBOARD ──
document.getElementById('questionInput').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); askQuestion(); }
});

// Load voices
speechSynth.onvoiceschanged = () => speechSynth.getVoices();
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Please enter a question."})
    try:
        answer = rag_chat(question)
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    print("\n✅ AI Course FAQ Assistant chal raha hai!")
    print("🌐 Browser mein kholo: http://localhost:5000\n")
    app.run(debug=False, port=5000)