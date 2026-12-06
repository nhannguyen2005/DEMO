@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

title Audio Story Studio — MMO Truyen Audio Trung - Viet

rem 1. Resolve uv executable from PATH or default user install path
set "UV_EXE="
where uv >nul 2>nul
if %errorlevel%==0 (
    set "UV_EXE=uv"
) else if exist "%USERPROFILE%\.local\bin\uv.exe" (
    set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
) else if exist "%LOCALAPPDATA%\Programs\uv\uv.exe" (
    set "UV_EXE=%LOCALAPPDATA%\Programs\uv\uv.exe"
)

if "%UV_EXE%"=="" (
    echo [LOI] Khong tim thay cong cu "uv".
    echo Hay cai uv bang PowerShell:
    echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    echo.
    pause
    exit /b 1
)

rem 2. Ensure Python 3.12 virtual environment is synced on first launch
if not exist ".venv\Scripts\python.exe" (
    echo [Khoi tao] Dang cai dat moi truong Python 3.12 qua uv...
    "%UV_EXE%" sync --python 3.12
    if errorlevel 1 (
        echo [LOI] Cai dat moi truong that bai. Vui long kiem tra ket noi mang.
        pause
        exit /b 1
    )
)

rem 3. Launch Audio Story Studio Desktop PySide6 GUI
echo Dang mo Audio Story Studio...
"%UV_EXE%" run python -m src.app.main
if errorlevel 1 (
    echo.
    echo [Canh bao] Ung dung da dong voi ma loi %errorlevel%.
    pause
    exit /b %errorlevel%
)
endlocal

