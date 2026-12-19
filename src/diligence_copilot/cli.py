"""Command line: prepare the filings, then start the website."""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from .answer import ChatModel
from .app import create_app
from .library import load_all, prepare, read_companies
from .models import Models

ROOT = Path(__file__).parent.parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(prog="diligence-copilot", description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="folder with companies.yaml")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="compare and index the downloaded filings")
    build.add_argument("ticker", nargs="*", help="only these companies (default: all)")

    serve = commands.add_parser("serve", help="start the website")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8700)

    args = parser.parse_args()
    load_dotenv(args.data.resolve().parent / ".env")
    print("Loading the search and checking models...", flush=True)
    models = Models()

    if args.command == "build":
        companies = read_companies(args.data / "companies.yaml")
        unknown = set(args.ticker) - {c.ticker for c in companies}
        if unknown:
            parser.error(f"not in companies.yaml: {', '.join(sorted(unknown))}")
        for company in companies:
            if args.ticker and company.ticker not in args.ticker:
                continue
            names = [f"{company.ticker}-{filing.year}.htm" for filing in company.filings]
            missing = [name for name in names if not (args.data / "filings" / name).exists()]
            if missing:
                print(f"{company.ticker}: skipped, no {' or '.join(missing)} in {args.data / 'filings'}")
                continue
            start = time.perf_counter()
            counts = prepare(company, args.data / "filings", args.data / "index", models)
            print(f"{company.ticker}: {counts} in {time.perf_counter() - start:.0f}s", flush=True)
        return

    ready = load_all(args.data / "index", models)
    if not ready:
        parser.error("nothing is prepared yet. Run: diligence-copilot build")
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    language_model = ChatModel(
        os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8080/v1"),
        os.environ.get("LLM_API_KEY", ""),
        os.environ.get("LLM_MODEL", "local"),
    )
    uvicorn.run(create_app(ready, models, language_model), host=args.host, port=args.port)
