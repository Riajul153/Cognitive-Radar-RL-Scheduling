import urllib.request
import urllib.parse
import json

queries = [
    "deep reinforcement learning beamforming",
    "deep reinforcement learning phased array",
    "reinforcement learning radar beam tracking"
]

print("Recent related literature from OpenAlex:\n")

for q in queries:
    url = f"https://api.openalex.org/works?search={urllib.parse.quote(q)}&sort=cited_by_count:desc&per-page=5"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    response = urllib.request.urlopen(req)
    data = json.loads(response.read())
    
    print(f"--- Query: '{q}' ---")
    for w in data['results']:
        title = w.get('title') or w.get('display_name', 'Unknown Title')
        year = w.get('publication_year', 'Unknown')
        cites = w.get('cited_by_count', 0)
        print(f"- {title} ({year}) [Citations: {cites}]")
    print("\n")
