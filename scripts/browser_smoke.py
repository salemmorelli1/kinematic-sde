"""Test the local dashboard, Pages artifact or public deployment in Chromium."""

import argparse
import json
import os
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from controller_smoke import controller
from playwright.sync_api import expect, sync_playwright


@contextmanager
def preview(api: bool) -> Iterator[str]:
    if api:
        import uvicorn

        from kinematic_sde.api import app

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            service = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
            task = threading.Thread(target=service.run, kwargs={"sockets": [sock]}, daemon=True)
            task.start()
            try:
                for _ in range(200):
                    if service.started:
                        break
                    time.sleep(0.05)
                assert service.started
                yield f"http://127.0.0.1:{sock.getsockname()[1]}/"
            finally:
                service.should_exit = True
                task.join(timeout=10)
        return
    static = Path(__file__).resolve().parents[1] / "dist"
    handler = partial(SimpleHTTPRequestHandler, directory=str(static))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        task = threading.Thread(target=server.serve_forever, daemon=True)
        task.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/kinematic-sde/"
        finally:
            server.shutdown()
            task.join(timeout=10)


def exercise(url: str, api: bool = False) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("KINEMATIC_CHROMIUM"))
        failures: list[str] = []
        for width in (1440, 390):
            page = browser.new_page(viewport={"width": width, "height": 940}, accept_downloads=True)
            page.set_default_timeout(90000 if api else 25000)
            page.on("pageerror", lambda e: failures.append(str(e)))
            page.on("response", lambda r: failures.append(r.url) if r.status >= 400 else None)
            page.goto(url)
            el = page.locator
            expect(el("html")).to_have_attribute("data-mode", "api" if api else "pages")
            revision = os.getenv("GITHUB_SHA")
            if revision and not api:
                expect(el("html")).to_have_attribute("data-revision", revision)
            el("#phase svg").wait_for()
            expect(el("#phase circle")).to_have_count(64)
            expect(el("#condition")).to_have_text("Sensors offline")
            assert page.evaluate("document.documentElement.scrollWidth") <= width
            old = el("#spread").inner_text()
            el("#band").select_option("split95")
            assert el("#spread").inner_text() != old
            el("#truth").uncheck()
            expect(el("#summary")).to_contain_text("Interval from")
            el("#baseline").check()
            el("#dots").check()
            assert el("#signal circle").count() > 10
            el("#cursor").press("Home")
            expect(el("#cursor")).to_have_value("0")
            el("#speed").select_option("20")
            el("#play").click()
            page.wait_for_function("Number(document.querySelector('#cursor').value)>0")
            el("#play").click()
            expect(el("#play")).to_have_attribute("aria-label", "Play")
            if width > 700:
                i = int(el("#cursor").input_value())
                el("#next").click()
                expect(el("#cursor")).to_have_value(str(i + 1))
                el("#prev").click()
                expect(el("#cursor")).to_have_value(str(i))
            el("[data-profile=delay]").click()
            el("#packets tbody").wait_for()
            expect(el("#condition")).to_have_text("Batch replay")
            expect(el("#packets")).to_contain_text("prior frames replayed")
            with page.expect_download() as handle:
                el("#download").click()
            payload = json.loads(handle.value.path().read_text(encoding="utf-8"))
            assert payload["profile"] == "delay" and len(payload["frames"]) == 161
            assert payload["frames"][75]["late"] > 0
            el("[data-profile=normal]").click()
            el("#phase svg").wait_for()
            expect(el("#condition")).to_have_text("Receiving")
            el("[data-view=bench]").click()
            el("#bench table").first.wait_for()
            expect(el("#bench")).to_contain_text("86.4%")
            assert page.evaluate("document.documentElement.scrollWidth") <= width
            with page.expect_download() as report:
                el("#exportResults").click()
            assert json.loads(report.value.path().read_text(encoding="utf-8"))["trials"] == 50
            el("[data-view=method]").click()
            el("[data-jump=load]").click()
            el("#phase svg").wait_for()
            expect(el("#change")).to_have_text("Change detected")
            assert not failures, failures
            page.close()
            print(f"All profiles, playback, intervals, exports and navigation passed at {width}px")
        controller(browser.new_page(), url)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", action="store_true")
    parser.add_argument("--url")
    opts = parser.parse_args()
    if opts.url:
        exercise(opts.url)
    else:
        with preview(opts.api) as site:
            exercise(site, opts.api)
