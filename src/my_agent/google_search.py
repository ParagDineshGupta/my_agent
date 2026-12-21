
import os
import json
import requests

from langchain.tools import tool


@tool
def google_search(query: str) -> str:
    """
    Search Google using Serper API.

    Args:
        query: Search query to execute.
    """
    url = "https://google.serper.dev/search"

    headers = {
        "X-API-KEY": os.environ["SERPER_API_KEY"],
        "Content-Type": "application/json"
    }

    payload = {
        "q": query,
        "gl": "in",
        "hl": "en",
        "num": 5
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=15
    )
    response.raise_for_status()

    data = response.json()

    results = [
        {
            "title": item.get("title"),
            "link": item.get("link"),
            "snippet": item.get("snippet")
        }
        for item in data.get("organic", [])
    ]

    return json.dumps(results, ensure_ascii=False)
