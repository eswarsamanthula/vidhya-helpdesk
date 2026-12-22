"""Launch the local Streamlit CLI with Windows socket handling for this process."""
import asyncio
import runpy
import sys

if __name__ == "__main__":
    # Avoid Proactor shutdown errors when a browser closes its socket abruptly.
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    sys.argv[1:1] = ["run", "app.py"]
    runpy.run_module("streamlit", run_name="__main__")
