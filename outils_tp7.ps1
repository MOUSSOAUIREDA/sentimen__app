# Fonctions du TP7. À charger dans chaque terminal, depuis la racine :  . .\outils_tp7.ps1
$script:ApiRag = if ($env:API_URL) { $env:API_URL.TrimEnd('/') } else { 'http://localhost:8000' }

function Send-Json {
    # Envoie et relit du JSON en UTF-8 : PowerShell 5.1 abîme les accents sinon.
    param([string]$Uri, $Corps, [string]$Methode = 'Post')
    $p = @{ Uri = $Uri; Method = $Methode; UseBasicParsing = $true; TimeoutSec = 300 }
    if ($null -ne $Corps) {
        $p.Body = [Text.Encoding]::UTF8.GetBytes(($Corps | ConvertTo-Json -Depth 10 -Compress))
        $p.ContentType = 'application/json; charset=utf-8'
    }
    $r = Invoke-WebRequest @p
    [Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray()) | ConvertFrom-Json
}

function Get-RagStats { Send-Json "$script:ApiRag/v1/rag/stats" $null 'Get' }

function Ask-Rag {
    param([Parameter(Mandatory)][string]$Question, [string]$Tp, [int]$K = 4)
    $corps = @{ question = $Question; k = $K }
    if ($Tp) { $corps.tp = $Tp }
    $r = Send-Json "$script:ApiRag/v1/rag/ask" $corps
    Write-Host $r.answer.reponse -ForegroundColor $(if ($r.answer.hors_corpus) { 'Yellow' } else { 'Green' })
    foreach ($c in $r.answer.citations) { Write-Host "  [$($c.source) | $($c.section)] $($c.extrait)" }
    Write-Host "  llm_appele : $($r.llm_appele), citations rejetées : $($r.citations_rejetees), latence : $($r.latence_s) s"
    $r.sources | Format-Table score, source, section -AutoSize
}

function Ask-Llm { param([Parameter(Mandatory)][string]$Question) python scripts\t1_appel.py $Question }

function Test-Ollama {
    try { (Send-Json 'http://localhost:11434/api/tags' $null 'Get').models | Select-Object name, size }
    catch { Write-Host 'Ollama ne répond pas : lancez-le depuis le menu Démarrer.' -ForegroundColor Red }
}
