# Examples

Scripts for the three public examples. Each fetches nothing by itself: fetch the example first with
`atgraph example fetch`, as the first lines of each script say.

| Script | What it does |
|---|---|
| `quickstart.sh` | The 36-zone example: a run at the default level, a simulation, one household explained, the verification. A few minutes plus the verification. |
| `fulton_every_eighth.py` | Prepares the Fulton County example for a run of every eighth household, the subset the documentation's validation page reports. |
| `full_region.sh` | The Atlanta region: a simulation and a run at the default level, with shadow pricing on as the performance page measures it. Needs a workstation. |
| `walk_time_policy.py` | Prepares a policy for any of the examples: walking time counts 10% less in the mode choice of trips (or by another factor). Prints the commands of the base run and the policy run. |

ATGraph contains no model data; the examples are assembled from the files ActivitySim 1.5.1 publishes.
