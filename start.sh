#!/bin/bash
# ============================================
# Chat with PDF - One-command launcher
# ============================================

echo ""
echo "╔══════════════════════════════════════╗"
echo "║   📚 Chat with PDF — FREE Setup      ║"
echo "╚══════════════════════════════════════╝"
echo ""

# Check Python
if ! command -v python3 &>/dev/null; then
  echo "❌ Python 3 not found. Install from https://python.org"
  exit 1
fi

# Check Ollama
if ! command -v ollama &>/dev/null; then
  echo "⚠️  Ollama not found. Installing..."
  curl -fsSL https://ollama.com/install.sh | sh
fi

# Create venv if needed
if [ ! -d "venv" ]; then
  echo "📦 Creating virtual environment..."
  python3 -m venv venv
fi

# Activate venv
source venv/bin/activate 2>/dev/null || source venv/Scripts/activate 2>/dev/null

# Install deps
echo "📦 Installing dependencies..."
pip install -r requirements.txt -q

# Copy .env if not exists
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "✅ Created .env file"
fi

# Start Ollama in background
echo "🤖 Starting Ollama..."
ollama serve &>/dev/null &
sleep 2

# Pull model if not present
MODEL=${OLLAMA_MODEL:-llama3.2}
echo "⬇️  Checking model: $MODEL"
ollama pull $MODEL

# Launch app
echo ""
echo "🚀 Starting PDF Chat server..."
echo "🌐 Open: http://localhost:8000"
echo ""
python app.py
