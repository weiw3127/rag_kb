import trafilatura
import time
from dataclasses import dataclass
import requests

@dataclass
class Article:
    url: str
    content: str
    domain: str
    char_count: int
    word_count: int

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

def fetch_article(url: str) -> Article | None:
    print(f"  Fetching: {url}")

    try:
        response = requests.get(url, headers=BROWSER_HEADERS, timeout=15)
        response.raise_for_status()
        html = response.text
    except requests.RequestException as e:
        print(f"  [FAILED] Could not download {url}: {e}")
        return None

    content = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        no_fallback=False,
    )

    if content is None or len(content.strip()) < 200:
        print(f"  [FAILED] Could not extract content from {url}")
        return None

    domain = url.split("/")[2]
    char_count = len(content)
    word_count = len(content.split())

    print(f"  [OK] {domain} — {char_count:,} chars / {word_count:,} words")

    return Article(
        url=url,
        content=content,
        domain=domain,
        char_count=char_count,
        word_count=word_count,
    )

# def fetch_article(url: str) -> Article | None:
#     print(f"Fetching: {url}")

#     downloaded = trafilatura.fetch_url(url)

#     if downloaded is None:
#         print(f"[FAILED] Could not download: {url}")
#         return None

#     content = trafilatura.extract(
#         downloaded,
#         include_comments=False,
#         include_tables=True,
#         no_fallback=False
#     )

#     if content is None or len(content.strip()) < 200:
#         print(f"Could not extract content from: {url}")
#         return None

#     domain = url.split("/")[2]
#     char_count = len(content)
#     word_count = len(content.split())

#     print(f"[OK] {domain} — {char_count:,} chars / {word_count:,} words")

#     return Article(
#         url=url,
#         content=content,
#         domain=domain,
#         char_count=char_count,
#         word_count=word_count
#     )


def fetch_articles(urls: list[str], delay: float = 1.0) -> list[Article]:
    articles = []
    failed = []

    print(f"\nFetching {len(urls)} articles...\n")

    for i, url in enumerate(urls, start=1):
        print(f"[{i}/{len(urls)}]")
        
        article = fetch_article(url)
        if article:
            articles.append(article)
        else:
            failed.append(url)

        if i < len(urls):
            time.sleep(delay)

    #staus check 
    print(f"\n{'='*50}")
    print(f"Fetched:  {len(articles)} articles successfully")
    print(f"Failed:   {len(failed)} articles")

    return articles


def preview_article(article: Article, chars: int = 500) -> None:
    print(f"\n{'='*50}")
    print(f"URL:    {article.url}")
    print(f"Domain: {article.domain}")
    print(f"Size:   {article.char_count:,} chars / {article.word_count:,} words")
    print(f"{'='*50}")
    print(article.content[:chars])
    print(f"\n... [{article.char_count - chars:,} more characters]")
    print(f"{'='*50}\n")

if __name__ == "__main__":
    # testing URLs
    test_urls = [
        "https://eugeneyan.com/writing/llm-experiments/",
        "https://simonwillison.net/2023/Oct/23/embeddings/",
    ]

    articles = fetch_articles(test_urls)
    if articles:
        preview_article(articles[0])