# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
# import os
# import sys
# sys.path.insert(0, os.path.abspath('.'))

# -- Project information -----------------------------------------------------
import os
from typing import Any, Dict  # noqa

from vizdoom import *  # noqa


project = "ViZDoom"
copyright = "2026 Farama Foundation"
author = "Farama Foundation"

# The full version, including alpha/beta/rc tags
# release = vizdoom.__version__

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.doctest",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.githubpages",
    "sphinx.ext.autosectionlabel",
    "myst_parser",
    "sphinx_github_changelog",
    "sphinx_sitemap",
]

# Make sure the target is unique
autosectionlabel_prefix_document = True

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["README.md"]

# Napoleon settings
# napoleon_use_ivar = True
napoleon_use_admonition_for_references = True
# See https://github.com/sphinx-doc/sphinx/issues/9119
napoleon_custom_sections = [("Returns", "params_style")]

# Autodoc
autoclass_content = "both"
autodoc_preserve_defaults = True

# If true, the current module name will be prepended to all description
# unit titles (such as .. function::).
add_module_names = False


# Shorten C++ module signatures
def strip_signatures(app, what, name, obj, options, signature, return_annotation):
    if signature is not None:
        signature = signature.replace(".vizdoom.", ".")

    if return_annotation is not None:
        return_annotation = return_annotation.replace(".vizdoom.", ".")

    return signature, return_annotation


def add_agent_links(app, pagename, templatename, context, doctree):
    """Fix the canonical URL and advertise each page's markdown version.

    Sphinx builds ``pageurl`` (used for ``rel="canonical"`` and ``og:url``) as
    ``pagename + ".html"`` even with the ``dirhtml`` builder, which produces a URL
    that 404s (``api/env.html`` rather than ``api/env/``). The canonical URL always
    uses the root (latest release) site, so versioned copies point to the latest docs.
    """
    if app.builder.name != "dirhtml":
        return

    context["pageurl"] = (
        f"{app.config.html_baseurl.rstrip('/')}/{app.builder.get_target_uri(pagename)}"
    )

    # The markdown builder writes ``<pagename>.md``, see the docs workflows
    if pagename in app.env.found_docs:
        md_href = context["pathto"](f"{pagename}.md", 1)
        context["metatags"] = (
            context.get("metatags", "")
            + f'\n<link rel="alternate" type="text/markdown" href="{md_href}" />'
        )


def setup(app):
    app.connect("autodoc-process-signature", strip_signatures)
    app.connect("html-page-context", add_agent_links)


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "celshast"
html_title = "ViZDoom Documentation"
html_baseurl = "https://vizdoom.farama.org"
html_copy_source = False
html_favicon = "_static/img/favicon.svg"
html_theme_options = {
    "light_logo": "img/vizdoom-black.svg",
    "dark_logo": "img/vizdoom-white.svg",
    "gtag": "G-2WTYRRTM02",
    "description": "",
    "image": "img/vizdoom-github.png",
    "versioning": True,
    "source_repository": "https://github.com/Farama-Foundation/ViZDoom/",
    "source_branch": "main",
    "source_directory": "docs/",
}

html_static_path = ["_static"]
# Files copied verbatim to the build root (robots.txt, llms.txt)
html_extra_path = ["_extra"]

# Sitemap (sphinx-sitemap), always listing the root (latest release) URLs.
# `site_url` needs the trailing slash as sphinx-sitemap concatenates it with the page link.
site_url = html_baseurl.rstrip("/") + "/"
sitemap_url_scheme = "{link}"
sitemap_excludes = [
    "404/",
    "search/",
    "genindex/",
    "py-modindex/",
    "_modules/*",
]

# Markdown version of each page (sphinx-markdown-builder, `-b markdown`), for LLMs and agents
# Links between pages are relative, so they stay within the same docs version
markdown_uri_doc_suffix = ".md"

html_css_files = []

# -- Generate Changelog -------------------------------------------------

sphinx_github_changelog_token = os.environ.get("SPHINX_GITHUB_CHANGELOG_TOKEN")


# -- Link check (`python docs/_scripts/linkcheck.py`) ---------------------------

linkcheck_timeout = 30
linkcheck_retries = 2
# GitHub renders line and heading anchors with JavaScript, so they can't be checked
linkcheck_anchors_ignore_for_url = [r"https://github\.com/"]
# These sites block automated requests (403 or dropped connections), though the pages exist
linkcheck_ignore = [
    r"https?://zdoom\.org",
    r"https://doomwiki\.org/",
    r"https://www\.doomworld\.com/",
    r"https://openreview\.net/",
    r"https://ieee-cog\.org/",
]
