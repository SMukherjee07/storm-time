@echo off
cd /d "%~dp0"
where py >nul 2>nul
if not errorlevel 1 (
    py -3 serve_preview.py
) else (
    python serve_preview.py
)
pause
