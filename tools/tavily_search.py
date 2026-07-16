from tavily import TavilyClient
from config.settings import get_settings

settings = get_settings()
client = TavilyClient(api_key=settings.tavily_api_key)


def search_web(queries: list[str], max_results: int = None) -> dict:
    """
    Run one or more search queries via Tavily and return aggregated results.
    """
    if max_results is None:
        max_results = settings.max_search_results

    all_results = []
    sources = []

    for query in queries:
        try:
            response = client.search(
                query=query,
                search_depth="advanced",
                max_results=max_results,
                include_answer=True,
                include_raw_content=False,
            )

            # Extract answer summary if available
            if response.get("answer"):
                all_results.append(f"[{query}]: {response['answer']}")

            # Extract individual results
            for result in response.get("results", []):
                content = result.get("content", "").strip()
                url = result.get("url", "")
                if content:
                    all_results.append(f"Source: {url}\n{content}")
                if url:
                    sources.append(url)

        except Exception as e:
            all_results.append(f"Search failed for query '{query}': {str(e)}")

    return {
        "findings": all_results,
        "sources": list(set(sources)),  # deduplicate
    }