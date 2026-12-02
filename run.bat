@echo off
echo ========================================
echo  Drug Discovery RAG Assistant
echo ========================================
echo.
echo Starting Ollama in background...
start "" "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"
timeout /t 3 /nobreak >nul

echo Starting FastAPI server...
echo Open http://localhost:8000/docs in your browser
echo Press Ctrl+C to stop.
echo.
rag_env\Scripts\uvicorn app:app --reload --port 8000
