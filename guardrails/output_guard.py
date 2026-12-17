
import re
from urllib.parse import urlparse


ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com"
}


def mask_sensitive_data(text):
    # Mask email addresses
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL REDACTED]",
        text
    )

    # Mask 10-digit phone numbers
    text = re.sub(
        r"(?<!\d)\d{10}(?!\d)",
        "[PHONE REDACTED]",
        text
    )

    # Mask 16-digit card-like numbers (spaces/hyphens optional)
    text = re.sub(
        r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)",
        "[CARD REDACTED]",
        text
    )

    return text


def remove_unapproved_links(text):
    url_pattern = r"https?://[^\s]+"

    def replace_url(match):
        url = match.group(0)
        domain = urlparse(url).hostname

        if domain and domain.lower() in ALLOWED_DOMAINS:
            return url

        return "[LINK REMOVED]"

    return re.sub(url_pattern, replace_url, text)


def protect_output(text):
    text = mask_sensitive_data(text)
    text = remove_unapproved_links(text)
    return text
