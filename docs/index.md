# MLIR-Based MQT Core / Catalyst Plugin

Use MQT Core's compiler passes inside a PennyLane 2 QNode compiled with
Catalyst, or import the captured circuit as a Core `QCOProgram`.
Catalyst and Core exchange textual MLIR through the translator shipped in the
plugin wheel.

```{toctree}
:hidden:

self
```

```{toctree}
:maxdepth: 1
:caption: User Guide
:hidden:

installation
references
CHANGELOG
UPGRADING
```

```{toctree}
:maxdepth: 1
:titlesonly:
:caption: Developers
:glob:
:hidden:

contributing
ai_usage
tooling
support
```

```{toctree}
:caption: Python API Reference
:maxdepth: 1
:hidden:

api/mqt/core/plugins/catalyst/index
```

## Compiler workflows

```{include} ../README.md
:start-after: <!-- compiler-example-start -->
:end-before: <!-- compiler-example-end -->
```

The circuit import omits terminal measurements and keeps measurements used for
feedback. During Catalyst compilation the transform preserves terminal readout,
including the requested wire order. Both directions discard barriers.
The bridge accepts constant unitary matrices and constant control polarities.
It reports a compilation error for postselection, state initialization, and
control regions that require explicit work wires.

## Contributors and Supporters

The _[Munich Quantum Toolkit (MQT)](https://mqt.readthedocs.io)_ is developed by
the [Chair for Design Automation](https://www.cda.cit.tum.de/) at the
[Technical University of Munich](https://www.tum.de/) and supported by
[MQSC](https://mq.sc). Among others, it is part of the
[Munich Quantum Software Stack (MQSS)](https://www.munich-quantum-valley.de/research/research-areas/mqss)
ecosystem, which is being developed as part of the
[Munich Quantum Valley (MQV)](https://www.munich-quantum-valley.de) initiative.

<div style="margin-top: 0.5em">
<div class="only-light" align="center">
  <img src="https://raw.githubusercontent.com/munich-quantum-toolkit/.github/refs/heads/main/docs/_static/mqt-logo-banner-light.svg" width="90%" alt="MQT Banner">
</div>
<div class="only-dark" align="center">
  <img src="https://raw.githubusercontent.com/munich-quantum-toolkit/.github/refs/heads/main/docs/_static/mqt-logo-banner-dark.svg" width="90%" alt="MQT Banner">
</div>
</div>

Thank you to all the contributors who have helped make the MLIR-based MQT Core /
Catalyst plugin a reality!

<p align="center">
  <a href="https://github.com/munich-quantum-toolkit/core-plugins-catalyst/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=munich-quantum-toolkit/core-plugins-catalyst" alt="Contributors to munich-quantum-toolkit/core-plugins-catalyst" />
  </a>
</p>

The MQT will remain free, open-source, and permissively licensed—now and in the
future. We are firmly committed to keeping it open and actively maintained for
the quantum computing community.

To support this endeavor, please consider:

- Starring and sharing our repositories:
  <https://github.com/munich-quantum-toolkit>
- Contributing code, documentation, tests, or examples via issues and pull
  requests
- Citing the MQT in your publications (see {doc}`References <references>`)
- Using the MQT in research and teaching, and sharing feedback and use cases
- Sponsoring us on GitHub:
  <https://github.com/sponsors/munich-quantum-toolkit>

<p align="center">
<iframe src="https://github.com/sponsors/munich-quantum-toolkit/button" title="Sponsor munich-quantum-toolkit" height="32" width="114" style="border: 0; border-radius: 6px;"></iframe>
</p>
