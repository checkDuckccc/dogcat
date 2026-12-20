@echo off
cd /d "%~dp0"

echo [1/4] Installing PyInstaller...
python -m pip install pyinstaller
if errorlevel 1 (
    echo [ERROR] Failed to install PyInstaller.
    pause
    exit /b 1
)

echo [2/4] Building CatDogApp with PyInstaller...
python -m PyInstaller --noconfirm --clean --onedir --name CatDogApp --add-data "web;web" app.py
if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    pause
    exit /b 1
)

echo [3/4] Copying outputs folder...
if not exist "outputs\best_model.keras" (
    echo [ERROR] outputs\best_model.keras not found.
    pause
    exit /b 1
)
xcopy /E /I /Y "outputs" "dist\CatDogApp\outputs\"
if errorlevel 1 (
    echo [ERROR] Failed to copy outputs folder.
    pause
    exit /b 1
)

echo [4/4] Creating CatDogApp-win64.zip...
if exist "CatDogApp-win64.zip" del /f /q "CatDogApp-win64.zip"
powershell -NoProfile -Command "Compress-Archive -Path 'dist\CatDogApp\*' -DestinationPath 'CatDogApp-win64.zip' -Force"
if errorlevel 1 (
    echo [ERROR] Failed to create zip.
    pause
    exit /b 1
)

echo.
echo [DONE] Created: %~dp0CatDogApp-win64.zip
pause
