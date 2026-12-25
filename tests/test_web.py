"""Check the launch command and the public boundary of the built workspace."""

import subprocess
import sys
from unittest.mock import Mock

import httpx
import pytest

from mini_llm_analytics import web


@pytest.fixture
def frontend(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "frontend"
    assets = root / "dist" / "assets"
    assets.mkdir(parents=True)
    (root / "pnpm-lock.yaml").touch()
    (root / "dist" / "index.html").write_text("<title>Workspace</title>")
    (root / "dist" / "mark.svg").write_text("<svg/>")
    (assets / "app.js").write_text("export {}")
    return root


@pytest.mark.anyio
async def test_workspace_exposes_only_public_routes(frontend, monkeypatch):
    monkeypatch.delenv("TABLE_AI", raising=False)
    dist = frontend / "dist"
    (dist / ".env").write_text("private")
    app = web.workspace(dist)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        cross = {"Sec-Fetch-Site": "cross-site"}
        page = await client.get("/", headers=cross)
        assert page.status_code == 200 and "<title>Workspace</title>" in page.text
        assert page.headers["x-frame-options"] == "DENY"
        assert (await client.get("/mark.svg")).headers["content-type"] == "image/svg+xml"
        assert (await client.get("/assets/app.js")).text == "export {}"
        assert (await client.get("/api/v1/health")).json() == {"status": "ok"}
        assert (await client.get("/api/v1/health", headers=cross)).status_code == 403
        assert (await client.get("/", headers={"host": "example.org"})).status_code == 400
        for path in ("/.env", "/assets/%2e%2e/.env", "/pnpm-lock.yaml", "/api/v1/missing"):
            assert (await client.get(path)).status_code == 404


def test_default_launch_builds_with_locks_and_keeps_settings_in_python(frontend, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mini-llm-analytics"])
    monkeypatch.setenv("API_KEY", "test-only")
    monkeypatch.setenv("TABLE_AI", "0")
    monkeypatch.setattr(web.shutil, "which", lambda _: "pnpm")
    command = Mock()
    server = Mock()
    monkeypatch.setattr(web.subprocess, "run", command)
    monkeypatch.setattr(web.uvicorn, "run", server)
    web.main()
    assert [call.args[0] for call in command.call_args_list] == [
        ["pnpm", "install", "--frozen-lockfile", "--ignore-scripts"],
        ["pnpm", "run", "build"],
    ]
    for call in command.call_args_list:
        assert call.kwargs["cwd"] == frontend and call.kwargs["check"]
        assert "API_KEY" not in call.kwargs["env"]
    assert server.call_args.kwargs == {"host": "127.0.0.1", "port": 8000, "access_log": False}


def test_skip_build_needs_no_node_and_detects_missing_bundle(frontend, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mini-llm-analytics", "--skip-build", "--port", "8001"])
    monkeypatch.setattr(web.shutil, "which", lambda _: None)
    server = Mock()
    monkeypatch.setattr(web.uvicorn, "run", server)
    web.main()
    assert server.call_args.kwargs["port"] == 8001
    (frontend / "dist" / "index.html").unlink()
    with pytest.raises(SystemExit, match="without --skip-build"):
        web.main()
    server.assert_called_once()


def test_failed_build_never_serves_previous_output(frontend, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mini-llm-analytics"])
    monkeypatch.setattr(web.shutil, "which", lambda _: None)
    server = Mock()
    monkeypatch.setattr(web.uvicorn, "run", server)
    with pytest.raises(SystemExit, match="Install Node.js"):
        web.main()
    monkeypatch.setattr(web.shutil, "which", lambda _: "pnpm")
    monkeypatch.setattr(
        web.subprocess, "run", Mock(side_effect=subprocess.CalledProcessError(1, "pnpm"))
    )
    with pytest.raises(SystemExit, match="Frontend command failed"):
        web.main()
    server.assert_not_called()


@pytest.mark.parametrize("args", [[], ["--port", "65536"]])
def test_bad_root_or_port_fails_before_build(tmp_path, monkeypatch, args):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["mini-llm-analytics", *args])
    with pytest.raises(SystemExit, match="2"):
        web.main()
