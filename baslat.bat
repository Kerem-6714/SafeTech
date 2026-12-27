@echo off
chcp 65001 >nul
title SafeTech Edge OS // Deneyap Yerel ISG Yapay Zeka Komuta Merkezi
cd /d "%~dp0"

echo ======================================================================
echo   SAFETECH EDGE OS v2.0 - DENEYAP KART YEREL YAPAY ZEKA MERKEZI
echo ======================================================================
echo   Sunucu baslatiliyor: http://127.0.0.1:8000
echo   Durdurmak icin bu pencerede CTRL+C tuslarina basin.
echo ======================================================================

start "" "http://127.0.0.1:8000"
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
pause
