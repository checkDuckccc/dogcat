@echo off
cd /d "%~dp0"

echo [1/3] Installing tensorflowjs...
python -m pip install tensorflowjs
if errorlevel 1 (
    echo [ERROR] Failed to install tensorflowjs.
    pause
    exit /b 1
)

echo [2/3] Exporting model to docs\tfjs_model...
python scripts\export_tfjs.py
if errorlevel 1 (
    echo [ERROR] Export failed.
    pause
    exit /b 1
)

echo [3/3] Downloading local tf.min.js for China access (no external CDN)...
powershell -NoProfile -Command "$urls = @('https://cdn.npmmirror.com/packages/%40tensorflow/tfjs/4.22.0/files/dist/tf.min.js','https://unpkg.com/@tensorflow/tfjs@4.22.0/dist/tf.min.js','https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js'); foreach ($u in $urls) { try { Invoke-WebRequest -Uri $u -OutFile 'docs\tf.min.js' -TimeoutSec 30 -UseBasicParsing; if ((Get-Item 'docs\tf.min.js').Length -gt 100000) { Write-Host 'Downloaded tf.min.js from' $u; exit 0 } } catch {} }; exit 1"
if errorlevel 1 (
    echo [ERROR] Failed to download tf.min.js. Check your network and retry.
    pause
    exit /b 1
)

echo.
echo [DONE] docs\ is now 100%% self-contained and ready for Tencent EdgeOne Pages!
echo Open https://edgeone.ai/pages and upload the docs\ folder.
pause
