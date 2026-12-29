@echo off
chcp 65001 >nul
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 if not exist venv\Scripts\python.exe (
  echo Falta Python. Instálalo desde https://www.python.org/downloads/ marcando "Add python.exe to PATH".
  pause
  exit /b 1
)
rem Se usa el Python que ya tenga todo instalado: el de la carpeta venv o el del sistema.
rem Con OpenVINO el análisis va unas 4 veces más rápido, así que también se comprueba.
set "PROBAR=import cv2, numpy, sklearn, supervision, ultralytics, openvino"
if exist venv\Scripts\python.exe venv\Scripts\python.exe -c "%PROBAR%" >nul 2>nul && start "" venv\Scripts\pythonw.exe src\app.py && exit /b 0
python -c "%PROBAR%" >nul 2>nul && start "" pythonw src\app.py && exit /b 0

echo Es la primera vez: hay que descargar los programas que usa Pizarra (unos minutos).
choice /c SN /m "¿Descargarlos ahora"
if errorlevel 2 exit /b 1
if not exist venv\Scripts\python.exe python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo No se pudieron instalar. Comprueba la conexión a internet.
  pause
  exit /b 1
)
start "" venv\Scripts\pythonw.exe src\app.py
