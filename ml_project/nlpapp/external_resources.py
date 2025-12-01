import requests
from django.conf import settings

GOOGLE_API_KEY = settings.GOOGLE_API_KEY
SEARCH_ENGINE_ID = settings.SEARCH_ENGINE_ID
YOUTUBE_API_KEYs = settings.YOUTUBE_API_KEY

def google_search(query, num=3):
    url = "https://www.googleapis.com/customsearch/v1"
    params = {
        "key": GOOGLE_API_KEY,
        "cx": SEARCH_ENGINE_ID,
        "q": query,
        "num": num
    }
    response = requests.get(url, params=params)
    results = []
    if response.status_code == 200:
        data = response.json()
        items = data.get("items", [])
        for item in items:
            results.append({
                "title": item.get("title", ""),
                "link": item.get("link", ""),
                "snippet": item.get("snippet", "")  # <-- protects against missing key
            })
    return results

def youtube_search(query, max_results=3):
    url = "https://www.googleapis.com/youtube/v3/search"
    params = {
        "key": YOUTUBE_API_KEYs,
        "q": query,
        "part": "snippet",
        "maxResults": max_results,
        "type": "video",
    }
    response = requests.get(url, params=params)
    videos = []
    if response.status_code == 200:
        data = response.json()
        for item in data.get("items", []):
            snippet = item.get("snippet", {})
            videos.append({
                "title": snippet.get("title", ""),
                "videoId": item["id"].get("videoId", ""),
                "description": snippet.get("description", ""),
                "url": f"https://www.youtube.com/watch?v={item['id'].get('videoId', '')}"
            })
    return videos
