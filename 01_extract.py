import json
import hashlib
import datetime
from lxml import etree as ET
from bs4 import BeautifulSoup
import trafilatura
import markdownify

# ——— CONFIG ———
WP_XML       = "persianhorizon.WordPress.2025-07-26.xml"
OUTFILE      = "clean_docs.jsonl"
# ——————————

def clean_html(html):
    # Try trafilatura first
    downloaded = trafilatura.extract(html, include_comments=False,
                                     output_format='xml')
    if downloaded:
        soup = BeautifulSoup(downloaded, 'lxml')
        return markdownify.markdownify(str(soup), heading_style="ATX")
    # Fallback to full page
    soup = BeautifulSoup(html, 'lxml')
    return markdownify.markdownify(str(soup), heading_style="ATX")

# Register the namespaces you’ll need
NS = {
    'content': 'http://purl.org/rss/1.0/modules/content/',
    'wp'     : 'http://wordpress.org/export/1.2/',
    'dc'     : 'http://purl.org/dc/elements/1.1/'
}

parser = ET.XMLParser(recover=True, huge_tree=True)
tree   = ET.parse(WP_XML, parser)
root = tree.getroot()
channel = root.find('channel')

with open(OUTFILE, "w", encoding="utf-8") as out:
    for item in channel.findall('item'):
        # Only published posts/pages
        status = item.find('wp:status', NS)
        post_type = item.find('wp:post_type', NS)
        if status is None or status.text != 'publish':  
            continue
        if post_type is None or post_type.text not in ('post', 'page'):
            continue

        title_el   = item.find('title')
        link_el    = item.find('link')
        content_el = item.find('content:encoded', NS)
        date_el    = item.find('wp:post_date', NS)

        title = title_el.text if title_el is not None else ""
        url   = link_el.text if link_el is not None else ""
        html  = content_el.text if content_el is not None else ""
        pub_date = date_el.text if date_el is not None else ""

        clean_md = clean_html(html)
        if not clean_md.strip(): 
            continue

        # Create a deterministic ID
        doc_id = hashlib.md5(url.encode()).hexdigest()
        doc = {
            "id": doc_id,
            "url": url,
            "title": title,
            "text": clean_md,
            "published_at": pub_date,
            "scraped_at": datetime.date.today().isoformat()
        }
        out.write(json.dumps(doc, ensure_ascii=False) + "\n")

print(f"Wrote {OUTFILE} with cleaned content.")
