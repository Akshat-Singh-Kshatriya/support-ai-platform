"""Pretend to be GitHub: send a signed "issue opened" event to the running API."""
import hashlib
import hmac
import json
import os
import sys
import uuid
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
title = sys.argv[1] if len(sys.argv) > 1 else "Primary side bar forgets its width when I hide and show it"
raw = json.dumps({"action": "opened", "issue": {"title": title, "body": "Steps: press Ctrl+B twice."}}).encode()
headers = {"X-GitHub-Event": "issues", "X-GitHub-Delivery": str(uuid.uuid4()), "X-Hub-Signature-256":
           "sha256=" + hmac.new(os.environ["WEBHOOK_SECRET"].encode(), raw, hashlib.sha256).hexdigest()}
url = os.getenv("API_URL", "http://127.0.0.1:8000") + "/webhooks/github"
for _ in range(2):  # the second, identical delivery must be ignored
    r = requests.post(url, data=raw, headers=headers, timeout=30)
    print(r.status_code, r.json())
