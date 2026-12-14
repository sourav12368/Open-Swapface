@echo off
setlocal EnableExtensions

set "ROOT_DIR=%~dp0"
set "APP_EXE=%ROOT_DIR%target\release\open-swapface.exe"

if not exist "%APP_EXE%" (
    echo Open Swapface native desktop app was not found at:
    echo   "%APP_EXE%"
    echo.
    echo Build it first from "%ROOT_DIR%" with:
    echo   cargo build --release --workspace
    echo.
    pause
    exit /b 1
)

start "" /D "%ROOT_DIR%" "%APP_EXE%" %*
endlocal
