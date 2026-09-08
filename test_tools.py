from dotenv import load_dotenv
load_dotenv()
import os, requests
from duckduckgo_search import DDGS
from datetime import datetime

# Weather
api_key = os.getenv('WEATHER_API_KEY')
print('Weather key set:', bool(api_key and api_key != 'your_openweathermap_key_here'))
r = requests.get(f'http://api.openweathermap.org/data/2.5/weather?q=Lahore&appid={api_key}&units=metric').json()
print('Weather:', r.get('main', {}).get('temp'), 'C -', r.get('weather', [{}])[0].get('description', r.get('message')))

# Search
with DDGS() as ddgs:
    res = list(ddgs.text('AI news', max_results=1))
print('Search:', res[0]['title'] if res else 'No results')

# DateTime
print('DateTime:', datetime.now().strftime('%A %d %B %Y %I:%M %p'))

# Calc
print('Calc 25*4 =', eval('25*4'))
