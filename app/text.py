"""Text cleaning shared by training, search and the agent."""
import re

DUP = re.compile(
    r"dup\w*\s+(?:of\s+)?(?:#|https://github\.com/microsoft/vscode/issues/)(\d+)", re.I)


def find_original(comments: list[str]) -> int | None:
    """Return the issue number a maintainer named as the original, if any."""
    for body in comments:
        if m := DUP.search(body or ""):
            return int(m.group(1))
    return None


def clean(text: str, limit: int = 1500) -> str:
    """Remove template noise, system info, images, mentions and links to other issues.

    Issue references are removed because "same as #123" would leak the answer.
    """
    t = text or ""
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"<details>.*?(</details>|$)", " ", t, flags=re.S)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)|<img[^>]*>", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"(?<!\w)(?:microsoft/vscode)?#\d+", " ", t)
    t = re.sub(r"(?<!\w)@[\w-]+", " ", t)
    t = re.sub(r"(?im)^.*(does this issue occur when all extensions|vs ?code version:|"
               r"os version:|commit:|electron:|chromium:|node\.js:|v8:|type: <b>).*$", " ", t)
    t = re.sub(r"<[^>\n]{1,40}>", " ", t)
    return re.sub(r"\s+", " ", t).strip()[:limit]
