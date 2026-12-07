"""Visit the Streamlit demo in a real browser so Community Cloud does not put it to sleep.

Streamlit counts only browser sessions (the app runs over a websocket), so a plain HTTP request does not
keep it awake. If the app is already asleep, this presses the "wake it back up" button and waits for it
to load. Exits non-zero only when the app does not come up at all.

Usage: python scripts/keep_awake.py [url]
"""

import sys

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "https://litephospho.streamlit.app/"
WAKE_BUTTON = "Yes, get this app back up!"
LOADED_TEXT = "LitePhospho"


def app_loaded(page) -> bool:
    """The app itself renders inside an iframe; look for its title in every frame."""
    for frame in page.frames:
        try:
            if frame.get_by_text(LOADED_TEXT).first.is_visible():
                return True
        except Exception:
            pass
    return False


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=60_000)
        try:
            page.get_by_role("button", name=WAKE_BUTTON).click(timeout=15_000)
            print("The app was asleep; asked Streamlit to wake it.")
        except PlaywrightTimeout:
            print("The app was awake.")
        for _ in range(60):  # up to about 5 minutes for a cold start
            if app_loaded(page):
                print(f"Loaded: {URL}")
                browser.close()
                return 0
            page.wait_for_timeout(5_000)
        page.screenshot(path="keep-awake-failure.png", full_page=True)
        browser.close()
        print(f"The app did not load within 5 minutes: {URL}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
