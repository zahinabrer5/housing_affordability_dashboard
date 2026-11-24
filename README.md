# Housing Affordability Dashboard for Canadian Cities

Compare household income data with housing/renting options in different Canadian cities. Uses historical data from 2019 to 2023.

### Installation

Run the following commands from the root directory after cloning:
```bash
python -m venv venv
source venv/bin/activate # or run the following on Windows' Command Prompt: venv\Scripts\activate.bat
pip install -r requirements.txt
python main.py # will tell you to make directories for data if not made already
panel serve app.py --show # enjoy :)
```
