@echo off
rem Builds sph_bench.exe and device_info.exe. Run from any terminal.
cd /d "%~dp0"
where cl >nul 2>nul
if not errorlevel 1 goto build
set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" set "VCVARS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul

:build
rem -arch=native compiles for the installed GPU; -lineinfo lets Nsight Compute show source lines.
nvcc -O3 -arch=native -o device_info.exe tools/device_info.cu || exit /b 1
nvcc -O3 -arch=native -lineinfo -std=c++17 -o sph_bench.exe src/main.cu src/particles.cu src/grid.cu src/sph_kernels.cu || exit /b 1
echo Build OK
