import os
import json
import requests
from dotenv import load_dotenv

load_dotenv()

REPO = os.environ.get("GITHUB_REPO_NAME", "flask")
OWNER = os.environ.get("GITHUB_REPO_OWNER", "pallets")
BASE_URL = "https://api.github.com/repos/{owner}/{repo}"
TOKEN = os.environ.get("GITHUB_TOKEN")

def github_get(url, params=None):
    headers = {"Accept": "application/vnd.github.v3+json"}
    if TOKEN:
        headers["Authorization"] = f"token {TOKEN}"

    response = requests.get(url, headers=headers, params=params)
    response.raise_for_status()
    return response.json()

def fetch_issues():
    issues_url = f"{BASE_URL.format(owner=OWNER, repo=REPO)}/issues"
    print(f"Fetching issues from {OWNER}/{REPO}...")

    issues = github_get(issues_url, params={"state": "all", "per_page": 1000})

    corpus = []

    for issue in issues:
        # Skip pull requests
        if "pull_request" in issue:
            continue

        issue_number = issue["number"]

        # Fetch comments
        comments = github_get(issue["comments_url"])

        # Fetch events
        events = github_get(issue["events_url"])

        artifact = {
            "issue": {
                "id": issue["id"],
                "number": issue_number,
                "url": issue["html_url"],
                "title": issue["title"],
                "body": issue.get("body"),
                "author": issue["user"]["login"],
                "created_at": issue["created_at"],
                "state": issue["state"],
                "closed_at": issue.get("closed_at"),
                "assignee": issue["assignee"]["login"] if issue.get("assignee") else None,
                "labels": [label["name"] for label in issue.get("labels", [])]
            },
            "comments": [
                {
                    "id": c["id"],
                    "author": c["user"]["login"],
                    "body": c["body"],
                    "created_at": c["created_at"]
                }
                for c in comments
            ],
            "events": [
                {
                    "id": e["id"],
                    "event": e["event"],
                    "actor": e["actor"]["login"] if e.get("actor") else None,
                    "created_at": e["created_at"],
                    "assignee": e.get("assignee", {}).get("login") if e.get("assignee") else None,
                    "label": e.get("label", {}).get("name") if e.get("label") else None
                }
                for e in events
            ]
        }

        corpus.append(artifact)

    os.makedirs("data", exist_ok=True)
    with open("data/corpus.json", "w") as f:
        json.dump(corpus, f, indent=2)

    print(f"Saved {len(corpus)} issues with events/comments to data/corpus.json")

if __name__ == "__main__":
    fetch_issues()