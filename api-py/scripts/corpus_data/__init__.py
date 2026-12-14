"""Hand-written technical knowledge base used to generate the seed corpus.

Each category module exposes ``CATEGORY``, ``PREFIX`` and ``CONCEPTS``: a list of
``(slug, name, tags, year, overview, internals, practice)`` tuples. Every concept
becomes three documents (one per facet), giving ~570 distinct docs overall.
"""

from . import ai_ml, databases, distributed_systems, python_lang, rust_lang

MODULES = [rust_lang, python_lang, distributed_systems, databases, ai_ml]
