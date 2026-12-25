"""Build the React workspace and serve it alongside the local API."""

import argparse
import os
import shutil
import subprocess
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from mini_llm_analytics.api import configured_planner, create_app


def build(frontend: Path) -> None:
    pnpm = shutil.which("pnpm")
    if not pnpm:
        raise SystemExit(
            "Install Node.js 24 and pnpm 11.25.0, then retry from the repository root."
        )
    env = os.environ.copy()
    for name in ("API_KEY", "API_URL", "MODEL", "TABLE_AI"):
        env.pop(name, None)
    for args in (["install", "--frozen-lockfile", "--ignore-scripts"], ["run", "build"]):
        try:
            subprocess.run([pnpm, *args], cwd=frontend, env=env, check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            raise SystemExit(f"Frontend command failed: pnpm {' '.join(args)}") from error


def workspace(dist: Path) -> FastAPI:
    """Expose the built entry point and assets only. Keep API routes independent."""
    if (
        not all((dist / name).is_file() for name in ("index.html", "mark.svg"))
        or not (dist / "assets").is_dir()
    ):
        raise SystemExit("Missing frontend build. Run again without --skip-build.")
    app = create_app(configured_planner())

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(dist / "index.html", headers={"X-Frame-Options": "DENY"})

    @app.get("/mark.svg", include_in_schema=False)
    def icon() -> FileResponse:
        return FileResponse(dist / "mark.svg", media_type="image/svg+xml")

    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="Local port (default 8000)")
    parser.add_argument("--skip-build", action="store_true", help="Reuse frontend/dist")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port between 1 and 65535.")
    frontend = Path.cwd() / "frontend"
    if not (frontend / "pnpm-lock.yaml").is_file():
        parser.error("Run from the Mini-LLM Analytics repository root.")
    if not args.skip_build:
        build(frontend)
    app = workspace(frontend / "dist")
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
