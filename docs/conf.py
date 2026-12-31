# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import codecs
import dataclasses
import os
import sys
from collections import Counter

import latexcodec  # noqa: F401 - registers the "ulatex" codec (a pybtex dependency)
import pybtex.plugin
import sphinxcontrib.bibtex.plugin
from pybtex.style.formatting.plain import Style as PlainStyle
from pybtex.style.labels import BaseLabelStyle
from sphinxcontrib.bibtex.style.referencing import BracketStyle
from sphinxcontrib.bibtex.style.referencing.author_year import (
    AuthorYearReferenceStyle,
)

# sys.path.insert(0, os.path.abspath('.'))
sys.path.insert(0, os.path.abspath(".."))
sys.path.insert(0, os.path.abspath("../src/"))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "physrisk"
copyright = "2024, OS-Climate"
author = "OS-Climate"

# The full version, including alpha/beta/rc tags
# release = "1.1.0"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

# The master toctree document.
master_doc = "index"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_toolbox.installation",
    "sphinx_toolbox.latex",
    "sphinx.ext.autosummary",
    "sphinx.ext.graphviz",
    "sphinx.ext.inheritance_diagram",
    "sphinx.ext.autosectionlabel",
    "sphinx_design",
    "sphinx.ext.intersphinx",
    "myst_nb",
    "sphinxcontrib.bibtex",
    "sphinx.ext.mathjax",
    "sphinx_simplepdf",
]

bibtex_bibfiles = ["references.bib"]
bibtex_encoding = "utf-8"


# The reference list uses the same author-year labels as citations in the text,
# e.g. [Dottori et al., 2016], sorted by author then year. Labels that would
# otherwise clash get a letter after the year (2016a, 2016b).
def _latex_to_text(text: str) -> str:
    return codecs.decode(text, "ulatex").replace("{", "").replace("}", "")


class _AuthorYearLabelStyle(BaseLabelStyle):
    def format_labels(self, sorted_entries):
        labels = [self._label(entry) for entry in sorted_entries]
        counts = Counter(labels)
        seen: Counter = Counter()
        for label in labels:
            if counts[label] > 1:
                seen[label] += 1
                yield label + chr(ord("a") + seen[label] - 1)
            else:
                yield label

    @staticmethod
    def _label(entry) -> str:
        persons = entry.persons.get("author") or entry.persons.get("editor") or []
        has_others = any(str(p) == "others" for p in persons)
        names = [
            _latex_to_text(" ".join(p.prelast_names + p.last_names))
            for p in persons
            if str(p) != "others"
        ]
        if not names:
            who = _latex_to_text(entry.fields.get("title", entry.key))
        elif len(names) >= 3 or has_others:
            who = f"{names[0]} et al."
        else:
            who = " and ".join(names)
        return f"{who}, {entry.fields.get('year', 'n.d.')}"


class _AuthorYearStyle(PlainStyle):
    default_label_style = "author_year"


pybtex.plugin.register_plugin("pybtex.style.labels", "author_year", _AuthorYearLabelStyle)
pybtex.plugin.register_plugin("pybtex.style.formatting", "author_year", _AuthorYearStyle)
bibtex_default_style = "author_year"


# Citations are author-year in square brackets, e.g. [Ward et al., 2011]. The
# default author-year style separates multiple citations with commas, which
# runs into the comma before the year; use semicolons instead:
# [Ward et al., 2020; World Resources Institute, 2020].
def _square_brackets() -> BracketStyle:
    return BracketStyle(left="[", right="]", sep="; ")


@dataclasses.dataclass
class _AuthorYearSquareStyle(AuthorYearReferenceStyle):
    bracket_parenthetical: BracketStyle = dataclasses.field(
        default_factory=_square_brackets
    )
    bracket_textual: BracketStyle = dataclasses.field(default_factory=_square_brackets)


sphinxcontrib.bibtex.plugin.register_plugin(
    "sphinxcontrib.bibtex.style.referencing",
    "author_year_square",
    _AuthorYearSquareStyle,
)
bibtex_reference_style = "author_year_square"

# Number figures, tables and (with the numbered methodology toctree) sections,
# so the methodology's {numref} cross-references read "Fig. 2.1", "Section 2.3".
numfig = True

# The methodology uses \coloneqq (mathtools), which MathJax 3 does not load by
# default.
mathjax3_config = {
    "loader": {"load": ["[tex]/mathtools"]},
    "tex": {"packages": {"[+]": ["mathtools"]}},
}

# Use the outputs already stored in the notebooks rather than re-executing
# them at build time (matches previous nbsphinx behavior).
nb_execution_mode = "off"

# Notebooks use $...$ / \(...\) / \[...\] math, which plain CommonMark would
# otherwise mangle (e.g. \[ is a valid backslash-escape in CommonMark).
# colon_fence allows ::: directive fences (used for remarks/notes in the
# methodology), which read better than nested backtick fences around math.
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]

# Generate GitHub-style #anchor targets for markdown headings up to h4, so
# in-page tables of contents (e.g. docs/SECURITY-SCANNING.md's) that link to
# "#some-heading" actually resolve.
myst_heading_anchors = 4

# text/markdown cell outputs (e.g. display(Markdown(...))) default to plain
# CommonMark, which has no table support and mangles "_" in identifiers as
# emphasis. "myst" reuses myst_enable_extensions above (tables work out of
# the box; "gfm" would also work but additionally requires linkify-it-py).
nb_render_markdown_format = "myst"

templates_path = ["_templates"]
# references.ipynb is a standalone utility (converts references.bib to a
# Word-importable Sources.xml) and is not part of the documentation itself.
# methodology/images/sources holds the editable sources of methodology
# figures (e.g. a notebook that needs S3 credentials), not pages.
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "references.ipynb",
    "methodology/images/sources",
]

# The api/v1 layer (request/response DTOs) and the kernel layer (internal
# domain types) deliberately reuse names like Asset, Tile, HazardDataRequest
# for their respective public- and internal-facing types. Autodoc can't tell
# which one a bare type-hint reference means, so it warns about ambiguity;
# that's inherent to the layering, not a docs bug, so suppress it here.
suppress_warnings = ["ref.python"]

# Not show module
python_module_index = False

# Summary
autosummary_generate = True

# Docstrings of private methods
autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "private-members": False,
}

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_logo = "images/OS-Climate-Logo.png"
html_theme = "sphinx_rtd_theme"
# html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]

# Don't show the code
html_show_sourcelink = True

html_theme_options = {
    "logo_only": False,
    # 'display_version': False,
    # Table of contents options
    "collapse_navigation": False,
    "style_nav_header_background": "#35424b",
    # "#e3e3e3",
}


html_sidebars = {
    "**": [
        "globaltoc.html",  # Índice general
        # 'localtoc.html',   # Índice local para cada archivo
        "searchbox.html",  # Cuadro de búsqueda
    ]
}

# This setting ensures that each section in your documentation is automatically assigned
# a unique label based on the document it belongs to.
autosectionlabel_prefix_document = True

# show the members in the order they appear in the source code, you can use the autodoc_member_order option.
autodoc_member_order = "bysource"
