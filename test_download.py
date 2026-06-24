import requests

urls = [
    "https://raw.githubusercontent.com/Arafath-MSM/Codsoft_MOVIE-GENRE-CLASSIFICATION/master/train_data.txt",
    "https://raw.githubusercontent.com/Arafath-MSM/Codsoft_MOVIE-GENRE-CLASSIFICATION/master/test_data.txt",
    "https://raw.githubusercontent.com/Arafath-MSM/Codsoft_MOVIE-GENRE-CLASSIFICATION/master/test_data_solution.txt"
]

for url in urls:
    print(f"Testing URL: {url}")
    try:
        r = requests.get(url, timeout=10)
        print(f"Status Code: {r.status_code}")
        print(f"Content Length: {len(r.content)} bytes")
        if r.status_code == 200 and len(r.content) > 0:
            print(f"Snippet: {r.text[:120]}")
    except Exception as e:
        print(f"Error: {e}")
    print("-" * 50)
