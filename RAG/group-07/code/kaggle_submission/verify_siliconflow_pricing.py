"""Read the public official price page; never read or send API credentials."""
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request

from frozen_protocol import MODEL


URL = "https://siliconflow.cn/pricing"


def verify():
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        raw = response.read(5000000)
    html = raw.decode("utf-8")
    decoder, chunks = json.JSONDecoder(), []
    # shortcut: parse the official site's current RSC data; fail closed if its schema changes.
    for match in re.finditer(r"self\.__next_f\.push\(", html):
        try:
            value, _ = decoder.raw_decode(html, match.end())
        except ValueError:
            continue
        if isinstance(value, list) and len(value) > 1 and value[0] == 1 and isinstance(value[1], str):
            chunks.append(value[1])
    models = []
    for line in "".join(chunks).splitlines():
        _, separator, payload = line.partition(":")
        if separator:
            try:
                value = json.loads(payload)
            except ValueError:
                continue
            if isinstance(value, dict) and value.get("modelName") == MODEL:
                models.append(value)
    if len(models) != 1:
        raise ValueError("Could not identify exactly one official price row for the selected model")
    model = models[0]
    free = ("(Free)" in model.get("DisplayName", "") and model.get("currency") == "¥"
            and model.get("priceUnit") == model.get("inputPriceUnit") == "/ M Tokens"
            and Decimal(model["price"]) == Decimal(model["inputPrice"]) == 0)
    if not free:
        raise ValueError("Current free-model price contract changed; verify paid-tier pricing before estimating cost")
    return {"verified": True, "model": MODEL, "source_url": URL,
            "verified_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
            "source_html_sha256": hashlib.sha256(raw).hexdigest(), "currency": "CNY",
            "input_price_per_million": 0.0, "output_price_per_million": 0.0,
            "evidence": {key: model[key] for key in ("modelName", "DisplayName", "price", "inputPrice", "currency", "priceUnit", "inputPriceUnit")},
            "billing_statement_verified": False}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        result = verify()
    except (OSError, ValueError, KeyError, InvalidOperation) as error:
        result = {"verified": False, "model": MODEL, "source_url": URL,
                  "input_price_per_million": None, "output_price_per_million": None,
                  "reason": "Current official selected-model pricing was not verified", "error_type": type(error).__name__}
    path = Path(__file__).resolve().parent / "siliconflow_pricing.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if result["verified"] or not (previous and previous.get("verified")):
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
