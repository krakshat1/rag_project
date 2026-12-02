"""
Fetches abstracts from PubMed using the free E-utilities API.
No API key required for small volumes (< 3 requests/second).
"""

import time
import requests
from typing import Optional
from tqdm import tqdm

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def search_pubmed(query: str, max_results: int = 100) -> list[str]:
    """Returns a list of PMIDs matching the query."""
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
    }
    response = requests.get(ESEARCH_URL, params=params, timeout=30)
    response.raise_for_status()
    pmids = response.json()["esearchresult"]["idlist"]
    return pmids


def fetch_abstracts(pmids: list[str], batch_size: int = 50) -> list[dict]:
    """
    Fetches title + abstract for each PMID.
    Returns list of dicts: {pmid, title, abstract, year, journal}
    """
    papers = []

    for i in tqdm(range(0, len(pmids), batch_size), desc="Fetching abstracts"):
        batch = pmids[i : i + batch_size]
        params = {
            "db": "pubmed",
            "id": ",".join(batch),
            "rettype": "abstract",
            "retmode": "xml",
        }
        response = requests.get(EFETCH_URL, params=params, timeout=60)
        response.raise_for_status()
        papers.extend(_parse_xml(response.text))
        time.sleep(0.4)  # stay under 3 req/s limit

    return papers


def _parse_xml(xml_text: str) -> list[dict]:
    """Parses PubMed XML response into paper dicts."""
    import xml.etree.ElementTree as ET

    papers = []
    root = ET.fromstring(xml_text)

    for article in root.findall(".//PubmedArticle"):
        try:
            pmid = article.findtext(".//PMID", default="")
            title = article.findtext(".//ArticleTitle", default="").strip()
            abstract_parts = article.findall(".//AbstractText")
            abstract = " ".join(
                (p.text or "") for p in abstract_parts
            ).strip()
            year = article.findtext(".//PubDate/Year", default="")
            journal = article.findtext(".//Journal/Title", default="")

            if abstract:  # skip papers with no abstract
                papers.append({
                    "pmid": pmid,
                    "title": title,
                    "abstract": abstract,
                    "year": year,
                    "journal": journal,
                })
        except Exception:
            continue

    return papers


def fetch_papers_for_queries(
    queries: list[str],
    max_per_query: int = 100,
) -> list[dict]:
    """Fetches papers for multiple queries, deduplicates by PMID."""
    all_pmids: set[str] = set()
    seen_pmids: list[str] = []

    print(f"Searching PubMed for {len(queries)} queries...")
    for query in queries:
        pmids = search_pubmed(query, max_results=max_per_query)
        new_pmids = [p for p in pmids if p not in all_pmids]
        all_pmids.update(new_pmids)
        seen_pmids.extend(new_pmids)
        print(f"  '{query}': {len(pmids)} results, {len(new_pmids)} new")
        time.sleep(0.4)

    print(f"\nTotal unique PMIDs: {len(seen_pmids)}")
    papers = fetch_abstracts(seen_pmids)
    print(f"Papers with abstracts: {len(papers)}")
    return papers


if __name__ == "__main__":
    # Quick test: fetch 5 papers and print the first one
    pmids = search_pubmed("GCN drug discovery protein ligand", max_results=5)
    print("PMIDs found:", pmids)
    papers = fetch_abstracts(pmids)
    if papers:
        p = papers[0]
        print(f"\nTitle: {p['title']}")
        print(f"PMID: {p['pmid']}  Year: {p['year']}")
        print(f"Abstract: {p['abstract'][:300]}...")
