@echo off
cd /d "%~dp0"
python -c "import huggingface_hub" 2>nul || python -m pip install --upgrade huggingface_hub
start "" pythonw "%~dp0hf_downloader.py"
