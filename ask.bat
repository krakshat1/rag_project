@echo off
REM Quick way to ask a question from the command line
REM Usage: ask.bat "What GCN architectures are used for binding prediction?"
if "%~1"=="" (
    echo Usage: ask.bat "your question here"
    exit /b
)
rag_env\Scripts\python -c "
from retriever import load_vector_db
from rag_chain import ask, get_llm
db = load_vector_db()
llm = get_llm()
result = ask('%~1', db, llm=llm)
print()
print('ANSWER:')
print(result['answer'])
print()
print('SOURCES:')
for s in result['sources']:
    print(f'  PMID:{s[\"pmid\"]} - {s[\"title\"][:70]} ({s[\"year\"]})')
print(f'Latency: {result[\"latency_ms\"]}ms')
"
