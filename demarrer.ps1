# Installe puis lance l'application : API (8000) et interface (8501), chacune dans sa fenêtre.
#   .\demarrer.ps1          sentiment seulement (installation légère)
#   .\demarrer.ps1 -Rag     ajoute l'assistant du TP7 (8502) : PyTorch, embedding et Ollama requis
param([switch]$Rag)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

function Invoke-Python {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Échec : python $args" }
}
function Start-Fenetre([string]$Commande) {
    Start-Process powershell -WorkingDirectory $PSScriptRoot -ArgumentList '-NoExit', '-Command', "& '$python' $Commande"
}

if (-not (Test-Path $python)) {
    py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 introuvable : winget install Python.Python.3.11' }
}
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
Invoke-Python -m pip install -q -r requirements-api.txt -r requirements-ui.txt pytest==8.3.*
if ($Rag) {
    Invoke-Python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
    Invoke-Python -m pip install -q -r requirements-rag.txt
}
if (-not (Test-Path data\demo_reviews.csv)) { Invoke-Python src\make_demo.py }
if (-not (Test-Path models\sentiment.joblib)) { Invoke-Python src\train.py }
if ($Rag) { Invoke-Python -m rag.ingest --vider }

Start-Fenetre '-m uvicorn api.main:app --port 8000'
Start-Fenetre '-m streamlit run ui\app.py --server.port 8501'
if ($Rag) { Start-Fenetre '-m streamlit run ui\rag_app.py --server.port 8502' }
Write-Host 'API : http://localhost:8000/docs   Interface : http://localhost:8501'
