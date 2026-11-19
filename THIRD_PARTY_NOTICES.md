# Third-party notices

ATGraph is distributed under the BSD 3-Clause License (see `LICENSE`).

## ActivitySim

ATGraph reads ActivitySim model configurations and reproduces the choices ActivitySim 1.5.1 makes
from them. To do so, parts of ATGraph follow ActivitySim's source closely: they evaluate the same
expressions in the same order, and some functions are adaptations of ActivitySim functions. The
modules concerned say so in their docstrings and are listed below. The settings overlay that
`atgraph example` writes for the `prototype_arc` examples is derived from ActivitySim's example
configuration.

ActivitySim is distributed under the following license.

```
BSD 3-Clause License

Copyright (c) Zephyr Foundation

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Modules that follow ActivitySim's source

The list is maintained with the code: a test fails when a module that names ActivitySim functions
in its docstring is missing here.

<!-- BEGIN MODULE LIST -->
<!-- END MODULE LIST -->

## Overpass

The documentation is set in Overpass and Overpass Mono (Copyright 2021 The Overpass Project Authors),
distributed under the SIL Open Font License, Version 1.1. The font files in `docs/_static/fonts/` are
subsets of the published fonts; the license is in `docs/_static/fonts/OFL.txt`. The fonts are part of
the documentation only, not of the installed package.
