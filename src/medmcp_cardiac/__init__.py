"""medmcp-cardiac — cine cardiac MRI and cardiac CT tools for the medmcp ecosystem."""

from importlib.metadata import PackageNotFoundError, version

# pyproject.toml is the only place the version is written; this reads it back
# from the installed distribution (as the core does with medmcp.__version__).
try:
    __version__ = version("medmcp-cardiac")
except PackageNotFoundError:  # a source tree that is not installed
    __version__ = "0.0.0+local"
