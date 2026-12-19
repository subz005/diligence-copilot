"""Download the annual reports listed in data/companies.yaml from sec.gov.

SEC asks automated tools to say who they are, so set a contact address first:

    SEC_CONTACT=you@example.com python scripts/fetch_filings.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import httpx
import yaml

DATA = Path(__file__).parent.parent / "data"


def main() -> None:
    contact = os.environ.get("SEC_CONTACT")
    if not contact:
        sys.exit("Set SEC_CONTACT to an email address. SEC refuses downloads without one.")
    companies = yaml.safe_load((DATA / "companies.yaml").read_text(encoding="utf-8"))
    (DATA / "filings").mkdir(exist_ok=True)
    headers = {"User-Agent": f"diligence-copilot {contact}"}
    with httpx.Client(headers=headers, timeout=90) as client:
        for company in companies:
            for filing in company["filings"]:
                target = DATA / "filings" / f"{company['ticker']}-{filing['year']}.htm"
                if target.exists():
                    print(f"{target.name}: already here")
                    continue
                response = client.get(filing["url"])
                if response.status_code == 403:
                    sys.exit(
                        "SEC refused the download. It pauses addresses that sent too many or undeclared "
                        "requests; wait ten minutes, or save the files from a browser into data/filings."
                    )
                response.raise_for_status()
                target.write_bytes(response.content)
                print(f"{target.name}: {len(response.content) / 1e6:.1f} MB", flush=True)
                time.sleep(1)  # SEC allows ten requests a second; stay far below it


if __name__ == "__main__":
    main()
