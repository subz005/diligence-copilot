"""Download the annual reports listed in data/companies.yaml from sec.gov.

SEC asks automated tools to say who they are, so set a contact address first:

    SEC_CONTACT=you@example.com python scripts/fetch_filings.py

SEC sometimes refuses scripts altogether. Then open the addresses in a browser, save each page under any
name, and collect them from the folder you saved to:

    python scripts/fetch_filings.py --from ~/Downloads
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path

import httpx
import yaml

DATA = Path(__file__).parent.parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--from", dest="folder", type=Path, help="folder with filings saved by a browser")
    folder: Path | None = parser.parse_args().folder

    (DATA / "filings").mkdir(exist_ok=True)
    wanted = {
        DATA / "filings" / f"{company['ticker']}-{filing['year']}.htm": filing["url"]
        for company in yaml.safe_load((DATA / "companies.yaml").read_text(encoding="utf-8"))
        for filing in company["filings"]
    }
    missing = {target: url for target, url in wanted.items() if not target.exists()}
    print(f"{len(wanted) - len(missing)} of {len(wanted)} filings are already here")
    if folder:
        folder = folder.expanduser()  # Windows shells pass "~" through unchanged
        collect(missing, folder)
    elif missing:
        download(missing)


def collect(missing: dict[Path, str], folder: Path) -> None:
    """Browsers may name a page after its title, so a filing is recognised by the schema it refers to."""
    saved: dict[str, Path] = {}
    for path in [*folder.glob("*.htm"), *folder.glob("*.html")]:
        schema = re.search(rb"[a-z]+-\d{8}(?=\.xsd)", path.read_bytes())
        if schema:
            saved[schema.group().decode()] = path
    for target, url in missing.items():
        source = saved.get(Path(url).stem)
        if source:
            shutil.copyfile(source, target)
            print(f"{target.name}: copied from {source.name}")
        else:
            print(f"{target.name}: still missing, save it from {url}")


def download(missing: dict[Path, str]) -> None:
    contact = os.environ.get("SEC_CONTACT")
    if not contact:
        sys.exit("Set SEC_CONTACT to an email address. SEC refuses downloads without one.")
    headers = {"User-Agent": f"diligence-copilot {contact}"}
    with httpx.Client(headers=headers, timeout=90) as client:
        for target, url in missing.items():
            response = client.get(url)
            if response.status_code == 403:
                sys.exit("SEC refused the download. Save the files with a browser instead: see --help.")
            response.raise_for_status()
            target.write_bytes(response.content)
            print(f"{target.name}: {len(response.content) / 1e6:.1f} MB", flush=True)
            time.sleep(1)  # SEC allows ten requests a second; stay far below it


if __name__ == "__main__":
    main()
