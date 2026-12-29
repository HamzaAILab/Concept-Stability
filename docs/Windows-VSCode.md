## Windows and VS Code

Extract the ZIP. Open the folder containing this README in VS Code. From Terminal → New Terminal, run these commands in PowerShell with Python 3.12 installed. They use the virtual environment directly without changing execution policy.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_pipeline.py
.\.venv\Scripts\python.exe dashboard.py
~~~

The dashboard opens [localhost](http://127.0.0.1:8765/). Keep the terminal open. Change inputs and select **Run** to recompute Experiment I at one budget. Close the server with Ctrl+C. Opening the HTML file alone will not run the calculations. The dashboard uses the built-in contexts, a fixed data seed of 42, all concepts and balanced sampling. The seed control varies the draws. A stratum count of zero selects the paper's automatic rule.

In VS Code select the interpreter under .venv, or substitute the full interpreter path above for python in each command below. On Linux or macOS use python3.12 -m venv .venv and .venv/bin/python. Tests were executed on Linux with Python 3.12.16.

