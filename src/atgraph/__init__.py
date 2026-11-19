"""ATGraph: an ActivitySim model run with every choice step as an explicit probability model.

    import atgraph

    run = atgraph.run(["overlay", "configs"], "data", "out", expect="stage3")
    run.table("trips"), run.matrices("trips_am.omx")
    atgraph.explain("out", household=45921)
    atgraph.verify(["overlay", "configs"], "data", "work")
    atgraph.open_run("out")

The public interface is the command line (``atgraph``), the names exported here (``atgraph.api``), and the formats
of the output directory, of its run manifest and of the verification report.  Everything else in the package
(``atgraph.engine``, ``atgraph.expect`` and the other subpackages) is internal: it is documented for contributors
and may change between versions.
"""

from ._version import __version__
from .api import Error, Run, explain, open_run, run, verify

__all__ = ["Error", "Run", "__version__", "explain", "open_run", "run", "verify"]
