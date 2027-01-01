"""Turn a URL into the same numbers the dataset uses, without any network lookup."""
import ipaddress

SYMBOLS = {
    "dot": ".", "hyphen": "-", "underline": "_", "slash": "/", "questionmark": "?",
    "equal": "=", "at": "@", "and": "&", "exclamation": "!", "space": " ", "tilde": "~",
    "comma": ",", "plus": "+", "asterisk": "*", "hashtag": "#", "dollar": "$", "percent": "%",
}
PARTS = ("url", "domain", "directory", "file", "params")
LENGTHS = {part: "length_url" if part == "url" else f"{part}_length" for part in PARTS}
FEATURES = (
    [f"qty_{name}_{part}" for part in PARTS for name in SYMBOLS]
    + list(LENGTHS.values())
    + ["qty_vowels_domain", "domain_in_ip"]
)


def split_url(url):
    """Split a URL as the dataset does: no scheme, and the first '?' is not counted."""
    url = url.strip().split("://", 1)[-1]
    if not url:
        raise ValueError("The URL is empty.")
    base, question, params = url.partition("?")
    domain, slash, path = base.partition("/")
    if not domain:
        raise ValueError("The URL has no domain.")
    return {
        "url": base + params,
        "domain": domain,
        "directory": slash + path if slash else None,
        "file": path.rsplit("/", 1)[-1] if slash else None,
        "params": params if question else None,
    }


def is_ip(domain):
    try:
        ipaddress.ip_address(domain.split(":")[0])
        return 1
    except ValueError:
        return 0


def extract(url):
    """Return every feature for one URL. A missing part is -1, as in the dataset."""
    parts = split_url(url)
    row = {}
    for part, text in parts.items():
        row[LENGTHS[part]] = -1 if text is None else len(text)
        for name, symbol in SYMBOLS.items():
            row[f"qty_{name}_{part}"] = -1 if text is None else text.count(symbol)
    row["qty_vowels_domain"] = sum(parts["domain"].lower().count(v) for v in "aeiou")
    row["domain_in_ip"] = is_ip(parts["domain"])
    return {name: row[name] for name in FEATURES}
