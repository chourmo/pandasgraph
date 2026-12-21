"""Sphinx configuration of the pandasgraph documentation"""

from importlib.metadata import version as _version

project = "pandasgraph"
author = "chourmo"
copyright = "chourmo"
release = _version("pandasgraph")
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "numpydoc",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]

# signatures with their type hints, descriptions from the numpydoc sections
autodoc_typehints = "signature"
autodoc_member_order = "bysource"
numpydoc_show_class_members = False
# every parameter documented, and only existing ones
numpydoc_validation_checks = {"PR01", "PR02", "GL08"}
# private members, and the methods documented by their class
numpydoc_validation_exclude = {
    r"\._[a-z]",
    r"\.__init__$",
    r"\.__new__$",
    r"\.__len__$",
    r"\.__repr__$",
}

# the README links to CHANGELOG.md, a page of these docs
myst_heading_anchors = 3
suppress_warnings = ["myst.xref_missing"]

html_theme = "pydata_sphinx_theme"
html_title = f"pandasgraph {release}"
html_theme_options = {
    "github_url": "https://github.com/chourmo/pandasgraph",
    "navigation_with_keys": False,
}
