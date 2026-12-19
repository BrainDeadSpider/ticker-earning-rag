@echo off
REM Windows equivalent of the Makefile. Usage:  make.bat <target>
REM Run this from the project folder with the virtual environment activated.

setlocal
if "%~1"=="" goto help

if /i "%~1"=="setup"     goto setup
if /i "%~1"=="check"     goto check
if /i "%~1"=="fixtures"  goto fixtures
if /i "%~1"=="test"      goto test
if /i "%~1"=="ingest"    goto ingest
if /i "%~1"=="index"     goto index
if /i "%~1"=="eval"      goto eval
if /i "%~1"=="calibrate" goto calibrate
if /i "%~1"=="report"    goto report
if /i "%~1"=="demo"      goto demo
if /i "%~1"=="stats"     goto stats
if /i "%~1"=="all"       goto all
if /i "%~1"=="clean"     goto clean
goto help

:help
echo.
echo   make.bat setup      install the package and its dependencies
echo   make.bat check      verify the install is working (run this first)
echo   make.bat test       run the test suite (no API key needed)
echo   make.bat fixtures   regenerate the synthetic test PDFs
echo.
echo   make.bat ingest     PDFs in data\raw  -^>  chunks
echo   make.bat index      chunks -^> BM25 + dense indexes
echo   make.bat eval       run all suites under both gate policies
echo   make.bat calibrate  judge vs your human grades
echo   make.bat report     render reports\REPORT.md
echo   make.bat all        ingest + index + eval + calibrate + report
echo.
echo   make.bat stats      corpus summary
echo   make.bat demo       scripted walkthrough
echo   make.bat clean      delete generated data (keeps your PDFs)
echo.
goto end

:setup
python -m pip install --upgrade pip
python -m pip install -e ".[llm,dev]"
goto end

:check
python scripts\check_setup.py
goto end

:fixtures
python scripts\make_fixtures.py tests\fixtures
goto end

:test
python -m pytest tests -q
goto end

:ingest
ticker ingest
goto end

:index
ticker index
goto end

:eval
ticker eval --suite all --gates annotate,redact
goto end

:calibrate
ticker calibrate
goto end

:report
ticker report
goto end

:demo
ticker demo
goto end

:stats
ticker stats
goto end

:all
ticker ingest || goto end
ticker index || goto end
ticker eval --suite all --gates annotate,redact || goto end
ticker calibrate
ticker report
goto end

:clean
if exist data\processed rmdir /s /q data\processed
if exist data\index rmdir /s /q data\index
if exist reports\eval_runs rmdir /s /q reports\eval_runs
if exist reports\context.json del /q reports\context.json
echo cleaned (data\raw and evalset were not touched)
goto end

:end
endlocal
