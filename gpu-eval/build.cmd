@echo off
setlocal
cd /d "%~dp0"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set VSLANG=1033
set CL=/utf-8
cmake -S src -B vkbuild -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DGGML_CCACHE=OFF -DLLAMA_CCACHE=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_OPENMP=ON -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl > configure.log 2>&1
if errorlevel 1 exit /b 2
cmake --build vkbuild --target llama-server -j 18 > build.log 2>&1
exit /b %errorlevel%
