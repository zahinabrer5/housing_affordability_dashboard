# Housing Affordability Dashboard for Canadian Cities

Compare Canadian household income data with housing/renting options in different Canadian cities.

Uses historical data from 2019 to 2023. I chose these years because the CMHC renting data's earliest records are from 2019 and Statistics Canada's latest household income data is from 2023.

### Installation

Run the following commands from the root directory after cloning:
```bash
python -m venv venv
source venv/bin/activate # or run the following on Windows' Command Prompt: venv\Scripts\activate.bat
pip install -r requirements.txt
python main.py # will tell you to make directories for data if not made already
panel serve app.py --show # enjoy :)
```

### Attributions

The original codebase was adapted from AI (especially since I was in a time crunch, since my partner dropped the semester and gave me a very short notice):
- Claude: https://claude.ai/share/89e1adb6-9da9-46ec-8f83-7c00e612731a
- Gemini: https://share.gemini.google/Y7AW7GfbAebU
