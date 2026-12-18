@echo off
cd /d C:\develop\avito-2026
.venv\Scripts\python.exe -X utf8 q35prep\watch_pc.py
if errorlevel 1 pause
