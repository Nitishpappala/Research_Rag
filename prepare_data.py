import requests
import pandas as pd
import time # Import time for rate-limiting (good practice)

# Base URL for Semantic Scholar Academic Graph API
SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"

def fetch_semantic_scholar_data(query="machine learning", max_results=1000):
    """
    Fetches paper data from the Semantic Scholar API with pagination.

    Args:
        query (str): The search query (e.g., "machine learning").
        max_results (int): The maximum total number of papers to retrieve (up to 10,000,000).

    Returns:
        list: A list of dictionaries, where each dictionary is a paper.
    """
    all_data = []
    limit = 1000 # Max results per request for the 'bulk' endpoint
    offset = 0
    total_fetched = 0

    # Fields to retrieve: title, abstract, and URL
    # Semantic Scholar uses the 'url' field for the paper's link
    fields = "title,abstract,url" 

    print(f"Fetching papers for topic: {query} (Max: {max_results})")

    while total_fetched < max_results:
        # Construct the API request URL with query, fields, limit, and offset for pagination
        params = {
            "query": query,
            "fields": fields,
            "limit": min(limit, max_results - total_fetched), # Adjust limit for the final page
            "offset": offset
        }

        try:
            response = requests.get(SEMANTIC_SCHOLAR_URL, params=params)
            
            if response.status_code == 429:
                print("⚠️ Rate limit hit. Waiting for 5 seconds...")
                time.sleep(5)
                continue # Retry the same request

            if response.status_code != 200:
                print(f"❌ Error fetching data from Semantic Scholar: Status {response.status_code}")
                print(response.text)
                return all_data

            data = response.json()
            
            if not data or 'data' not in data:
                print("✅ No more papers to retrieve.")
                break

            papers = data['data']
            all_data.extend(papers)
            total_fetched += len(papers)

            # Update offset for the next page
            offset += len(papers) 

            # Break if the last request returned fewer than the requested limit
            if len(papers) < limit or total_fetched >= max_results:
                break

            print(f"📄 Retrieved {len(papers)} papers in this batch. Total: {total_fetched}")
            
            # Rate limit politeness: The unauthenticated rate limit is 100 requests per 5 minutes.
            # A 3-second sleep ensures you don't exceed a basic rate limit of 1 request/second.
            time.sleep(3) 

        except requests.RequestException as e:
            print(f"❌ An error occurred during the request: {e}")
            break

    print(f"✅ Final total retrieved papers: {total_fetched}")
    return all_data

# Example usage
if __name__ == "__main__":
    # You can safely request a higher number here, like 1000 or more,
    # and the pagination logic will handle it.
    topic = input("Enter a research topic: ")
    papers = fetch_semantic_scholar_data(topic, max_results=500) 
    
    if papers:
        df = pd.DataFrame(papers)
        # Rename columns for clarity/consistency with your original script
        df = df.rename(columns={"url": "s2_url", "abstract": "abstract"}) 
        df.to_csv("papers.csv", index=False)
        print("✅ Saved papers.csv successfully!")
    else:
        print("No papers retrieved to save.")