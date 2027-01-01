Database access
===============

HPC-oriented SQLite helpers for reading and writing GO/TS optimizer databases.
For typical workflows, reload minima with
:func:`~scgo.load_previous_run_results` or
:func:`~scgo.database.load_reference_structures_cached` (:doc:`/output_layout`).

Low-level connections (:func:`~scgo.database.connection.get_connection`) apply
SCGO SQLite PRAGMAs while preserving the existing journal mode
(``wal_mode=None``). :func:`~scgo.database.transactions.database_transaction`
and :func:`~scgo.database.retry_transaction` use ``isolation_level="IMMEDIATE"``
with ``SAVEPOINT`` nesting and transient-lock retries. Structure tags, DB
stamps, and run-dir JSON live in :doc:`metadata`.

.. automodule:: scgo.database
   :members:
   :show-inheritance:
   :exclude-members: _*

.. automodule:: scgo.database.helpers
   :members:
   :show-inheritance:
   :exclude-members: _*

.. automodule:: scgo.database.transactions
   :members:
   :show-inheritance:
   :exclude-members: _*

.. autofunction:: scgo.database.connection.get_connection
.. autofunction:: scgo.database.connection.apply_sqlite_pragmas

.. automodule:: scgo.database.streaming
   :members: iter_relaxed_structures, relaxed_rows_where_clause
   :show-inheritance:

.. automodule:: scgo.database.registry
   :members:
   :show-inheritance:
   :exclude-members: _*
