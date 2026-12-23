"""Launch the local Streamlit CLI with Windows socket handling for this process."""
import asyncio
import os
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    # Avoid Proactor shutdown errors when a browser closes its socket abruptly.
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    os.environ.setdefault("OVIT_EVENT_FILE", str(Path(__file__).resolve().parents[1] / ".local" / "assistant.jsonl"))
    sys.argv[1:1] = ["run", "app.py"]
    runpy.run_module("streamlit", run_name="__main__")
