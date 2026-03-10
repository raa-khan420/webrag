# 🤖 WebRAG — AI Course FAQ Assistant

A smart AI assistant that searches the web in **real-time** and answers your questions using **LLaMA3** running locally on your computer.

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-3.0-black?style=flat-square&logo=flask)
![LLaMA3](https://img.shields.io/badge/LLaMA3-Local-orange?style=flat-square)
![RAG](https://img.shields.io/badge/RAG-Architecture-purple?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## ✨ Features

- 🌐 **Real-time Web Search** — Searches the internet for fresh, up-to-date answers
- 🧠 **RAG Architecture** — Retrieval Augmented Generation for accurate responses
- 🤖 **Animated Robot** — Lip-syncs while speaking the answer aloud
- 🔊 **Text-to-Speech** — AI reads the answer out loud automatically
- 💾 **Local AI** — LLaMA3 runs on your own computer, no cloud needed
- ⚡ **Vector Search** — ChromaDB stores and retrieves relevant information
- 🎨 **Beautiful UI** — Dark purple design with animated grid background

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/raa-khan420/webrag.git
cd webrag
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Install Ollama
Download from: [https://ollama.com](https://ollama.com)

### 4. Download AI models
```bash
ollama pull llama3
ollama pull nomic-embed-text
```

### 5. Add your Tavily API key
Create a `.env` file:
```
TAVILY_API_KEY=your_key_here
```
Get free key from: [https://tavily.com](https://tavily.com)

### 6. Run the app
```bash
python app.py
```

### 7. Open in browser
```
http://localhost:5000
```

---

## 🏗️ How It Works (RAG Pipeline)

```
User asks a question
        ↓
Tavily searches the internet (5 results)
        ↓
Text split into chunks (800 tokens)
        ↓
ChromaDB stores chunks as vectors
        ↓
Most relevant chunks retrieved
        ↓
LLaMA3 generates final answer
        ↓
Robot speaks the answer aloud 🔊
```

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python + Flask | Backend & Web Server |
| Groq API / Ollama | Local AI inference |
| LLaMA3 | Language model |
| LangChain | RAG pipeline |
| ChromaDB | Vector database |
| Tavily API | Real-time web search |
| HTML/CSS/JS | Frontend UI |

---

## 📁 Project Structure

```
webrag/
├── app.py              # Main Flask app + HTML frontend
├── requirements.txt    # Python dependencies
├── .env                # API keys (never commit this!)
├── .gitignore          # Git ignore rules
└── README.md           # Project documentation
```

---

## 🔒 Security Note

Never commit your `.env` file to GitHub. Your API keys are private!

---

## 👨‍💻 Made By

**Ikrama Khan** — SMIT Student | Built with ❤️ using Python & LLaMA3

---

## ⭐ Show Your Support

If you found this helpful, please give it a **star** on GitHub! ⭐
