__all__: list[str] = ["__version__"]

#: `pyproject.toml`'s, which a test holds it to. No module here may ask `importlib` for it
#: (`tests/test_cli_guardrails.py`).
__version__ = "0.1.0"
