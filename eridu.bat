@echo off 
call "%~dp0venv\Scripts\activate" 
python -m eridutuner.cli %* 
