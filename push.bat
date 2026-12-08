@echo off
cd /d "%~dp0"

echo === Drug Discovery RAG — Push to GitHub ===

git add -A
git status

set /p MSG="Commit message: "

git commit -m "%MSG%"
git push origin master

echo.
echo Done! Check: https://github.com/krakshat1/rag_project
pause
