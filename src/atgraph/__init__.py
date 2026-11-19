"""ATGraph: an ActivitySim model run with every choice step as an explicit probability model.

The public interface is the command line (``atgraph``), the names exported here, and the formats of
the output directory and of its run manifest.  Everything else in the package (``atgraph.engine``,
``atgraph.expect`` and the other subpackages) is internal: it is documented for contributors and may
change between versions.
"""

from ._version import __version__

__all__ = ["__version__"]
