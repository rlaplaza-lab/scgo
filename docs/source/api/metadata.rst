Metadata
========

Structure tags, run-directory records, DB identity stamps, and output-JSON
provenance headers. These are **separate schemas** that share a package
namespace only.

Structure tags (ASE Atoms)
--------------------------

Per-structure annotations live in ``atoms.info['key_value_pairs']`` (ASE's
durable SQLite JSON column). Use :mod:`scgo.metadata.atoms` exclusively.

.. automodule:: scgo.metadata.atoms
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*

Final-minima SQL tagging
------------------------

.. automodule:: scgo.metadata.persist
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*

Output-JSON provenance header
-----------------------------

Shared header for ``metadata.json``, NEB/TS summaries, timing files, and
cluster-adsorbate relaxed-structure ``info`` dicts (``schema_version`` = 4).

.. automodule:: scgo.metadata.provenance
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*

Run-directory records
---------------------

``run_*/metadata.json`` params/composition snapshots and run-id helpers.
:func:`~scgo.metadata.run_dir.resolve_run_id_from_db_path` scans parent path
segments innermost-to-outermost, preferring a canonical
``run_YYYYMMDD_HHMMSS_ffffff`` directory segment, falling back to the innermost
``run_*`` parent directory segment, and returning ``None`` when no ``run_*``
parent exists (never using the filename as a fake run id).

.. automodule:: scgo.metadata.run_dir
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*

SQLite DB stamp
---------------

SCGO uses the pure ASE SQLite layout plus an explicit ``scgo_metadata`` schema
stamp (``schema_version`` = 2, distinct from the output-JSON header version).
:func:`~scgo.metadata.db_stamp.is_scgo_db` requires **both**
``created_by == 'scgo'`` and ``schema_version == 2``
(``CURRENT_DB_SCHEMA_VERSION``) in ``scgo_metadata``; databases missing
``schema_version`` or carrying a non-integer or mismatched version are rejected.

.. automodule:: scgo.metadata.db_stamp
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: _*
