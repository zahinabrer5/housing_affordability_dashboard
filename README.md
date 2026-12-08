# Housing Affordability Dashboard for Canadian Cities

Compare Canadian household income data with housing/renting options in different Canadian cities.

Uses historical data from 2019 to 2023. I chose these years because the CMHC renting data's earliest records are from 2019 and Statistics Canada's latest household income data is from 2023.

![Screenshot of the dashboard](img/screenshot.png)

---

### Installation

Run the following in Command Prompt or a terminal:
```bash
git clone https://github.com/zahinabrer5/housing_affordability_dashboard.git
cd housing_affordability_dashboard
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
panel serve app.py --show
```
**Notes**:
- To activate the virtual environment (`venv`) in Linux, run `source venv/bin/activate`
- The processed data is already included in this repo, but if you want to download and analyze/process the data again, run `python main.py` before the `panel` command.

---

### Attributions

The majority of the codebase has been adapted from AI, but don't worry, I checked over the code and made corrections and customizations as required. I did this mostly because I was in a time crunch, since my partner dropped the semester and gave me a very short notice. Also, I'm sad to say this, but AI has gotten way better at programming and rapid software development to the point that it's better than 99% of human programmers. :(
- Claude: <https://claude.ai/share/89e1adb6-9da9-46ec-8f83-7c00e612731a>
- Gemini: <https://share.gemini.google/sNSHToN1TQto>
