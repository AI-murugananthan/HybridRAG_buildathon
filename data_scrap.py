
import requests
from bs4 import BeautifulSoup
from markdownify import markdownify
import re

# Target URL
url = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"

# Output file
output_file = "tnau_schemes.md"

# Request webpage
headers = {
    "User-Agent": "Mozilla/5.0"
}

response = requests.get(url, headers=headers, timeout=30)
response.raise_for_status()

# Parse HTML
soup = BeautifulSoup(response.text, "html.parser")

# Remove unwanted tags
for tag in soup(["script", "style", "nav", "footer"]):
    tag.decompose()

# Extract body content
body = soup.find("body")

if body is None:
    raise Exception("Webpage body not found")

# Convert HTML to Markdown
markdown_text = markdownify(
    str(body),
    heading_style="ATX",
    bullets="-"
)

# Find the actual schemes content
start_text = "State Level Schemes"

start_index = markdown_text.find(start_text)

if start_index == -1:
    raise Exception("Schemes content not found in webpage")

# Remove content before schemes
markdown_text = markdown_text[start_index:]

# Clean excessive blank lines
markdown_text = re.sub(r"\n{3,}", "\n\n", markdown_text)

markdown_text = markdown_text.strip()

# Add Markdown title and source
final_content = f"""# TNAU Paddy Schemes

Source: {url}

---

{markdown_text}
"""

# Save Markdown file
with open(output_file, "w", encoding="utf-8") as file:
    file.write(final_content)

print("Scraping completed successfully!")
print(f"File saved: {output_file}")
print(f"Extracted characters: {len(markdown_text)}")
