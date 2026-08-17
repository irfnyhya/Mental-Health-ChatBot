import os

PACKAGE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def static_path(*parts):
    """Absolute path into ChatbotWebsite/static, independent of process cwd."""
    return os.path.join(PACKAGE_ROOT, "static", *parts)
