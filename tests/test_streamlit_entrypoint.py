from pathlib import Path
import os
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"


def test_streamlit_entrypoint_imports_own_modules_from_app_directory() -> None:
    code = r"""
import runpy
import sys
import types

class Context:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

streamlit = types.ModuleType("streamlit")
streamlit.session_state = {}
streamlit.set_page_config = lambda *args, **kwargs: None
streamlit.title = lambda *args, **kwargs: None
streamlit.info = lambda *args, **kwargs: None
streamlit.caption = lambda *args, **kwargs: None
streamlit.warning = lambda *args, **kwargs: None
streamlit.header = lambda *args, **kwargs: None
streamlit.cache_resource = lambda func: func
streamlit.cache_data = lambda func: func
streamlit.sidebar = Context()
streamlit.form = lambda *args, **kwargs: Context()
streamlit.expander = lambda *args, **kwargs: Context()
streamlit.selectbox = lambda label, options, **kwargs: options[0] if options else None
streamlit.form_submit_button = lambda *args, **kwargs: False
streamlit.text_input = lambda *args, **kwargs: ""
sys.modules["streamlit"] = streamlit

xai = types.ModuleType("src.xai")
xai.explain_yield_rows = lambda *args, **kwargs: []
xai.generate_leg_explanation = lambda *args, **kwargs: {}
xai.generate_plan_summary = lambda *args, **kwargs: {}
xai.normalize_leg_signals = lambda *args, **kwargs: {}
xai.normalize_price_band = lambda *args, **kwargs: {
    "price_source_status": "unavailable",
    "flags": ["PRICE_BAND_UNAVAILABLE"],
}
sys.modules["src.xai"] = xai

runpy.run_path("streamlit_app.py", run_name="__main__")
"""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=APP_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
