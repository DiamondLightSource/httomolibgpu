@echo off
setlocal

echo ********************************************************************************
echo                         Starting the Sphinx script
echo ********************************************************************************
echo                     Creating API files and HTML pages...

rem Resolve all paths relative to the directory containing this batch file.
set "SCRIPT_DIR=%~dp0"
set "OUTPUT_DIR=%SCRIPT_DIR%build"
if not "%~1"=="" set "OUTPUT_DIR=%~f1"

rem Match sphinx-build.sh: regenerate API pages using the project templates.
set "SPHINX_APIDOC_OPTIONS=members,show-inheritance,undoc-members"
python -m sphinx.ext.apidoc -feT -t "%SCRIPT_DIR%source\_templates" -o "%SCRIPT_DIR%source\api" "%SCRIPT_DIR%..\httomolibgpu"
if errorlevel 1 goto :apidoc_failed

rem Refresh viewcode pages without deleting the rest of the build output.
if exist "%OUTPUT_DIR%\_modules" (
    rmdir /s /q "%OUTPUT_DIR%\_modules"
    if errorlevel 1 goto :cleanup_failed
)

rem -a writes all output files.
rem -E rebuilds the Sphinx environment without using the saved cache.
rem -b html selects the HTML builder.
rem -W treats warnings as errors; --keep-going reports all warnings in one run.
python -m sphinx -W --keep-going -a -E -b html "%SCRIPT_DIR%source" "%OUTPUT_DIR%"
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo ERROR: Sphinx build failed with exit code %EXIT_CODE%.
) else (
    echo.
    echo Sphinx documentation built successfully.
    echo Output: "%OUTPUT_DIR%\index.html"
)

exit /b %EXIT_CODE%

:apidoc_failed
set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo ERROR: API page generation failed with exit code %EXIT_CODE%.
exit /b %EXIT_CODE%

:cleanup_failed
echo.
echo ERROR: Unable to remove the generated source-page cache in "%OUTPUT_DIR%\_modules".
exit /b 1
