# Installation

The plugin targets PennyLane 2 and the corresponding `mqt-core[pennylane]`
release. During development, test it with the Core candidate and PennyLane
wheels identified by the candidate's lockfile.

For a released version, install the platform wheel in a new environment.

```console
python -m pip install --only-binary=:all: mqt-core-plugins-catalyst
python -c "from mqt.core.plugins.catalyst import mqt_pipeline, to_qco"
```

The wheel contains the native translator. Its platform support follows the
intersection of the Core, PennyLane 2, Catalyst, and Lightning wheels.

(development-setup)=

## Development setup

Use a C++20 compiler and CMake 3.29 or newer. The build obtains MQT Core from
the revision selected in `cmake/ExternalDependencies.cmake`. For an existing
Core source checkout, set the CMake variable
`FETCHCONTENT_SOURCE_DIR_MQT-CORE` to its absolute path.

### Test the two candidate wheels

Check out the Core revision used by the translator. From the plugin checkout,
`python tools/check_wheel.py --core-ref` prints that revision. Use the Core
wheel built for that commit and the plugin wheel built for your platform.
Both paths below refer to wheel files.

```sh
uv sync --directory "$CORE_CHECKOUT" --locked --extra pennylane --no-dev --no-install-project --no-build
. "$CORE_CHECKOUT/.venv/bin/activate"
uv --no-config pip install --no-index "$CORE_WHEEL" "$PLUGIN_WHEEL"
uv --no-config pip check
python tools/check_wheel.py
```

Core's lockfile selects compatible PennyLane 2, Catalyst, and Lightning
development wheels for each platform. For contributor tooling, use the plugin's
lockfile with `uv sync --locked`. When changing the Core revision, update both
`cmake/ExternalDependencies.cmake` and `tool.uv.sources` in `pyproject.toml`,
then regenerate the lock with `uv lock`.

### Prepare a public release

Select the first published Core version that provides the `pennylane` extra
and accepts `allow_unregistered_dialects=True` in `QCOProgram.from_mlir_str`.
Set the plugin's Core dependency floor to that version and point the CMake and
uv sources at its matching release tag. The declared PennyLane versions must
resolve to wheels on PyPI. Run the CD workflow manually to verify a clean
installation on every supported platform before publishing the plugin release.

(setting-up-mlir)=

## LLVM and MLIR for source builds

MQT Core selects the LLVM/MLIR SDK for the translator. It provisions the
matching SDK when needed. For the PennyLane 2 candidate, the release SDK is
LLVM/MLIR 23.1.6. To use an existing installation, point CMake at its package
configurations.

```sh
cmake -S . -B build -G Ninja \
  -DMLIR_DIR="$LLVM_PREFIX/lib/cmake/mlir" \
  -DLLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm"
cmake --build build --target mqt-catalyst-opt
```

To build a Python wheel from the same checkout, set `CMAKE_PREFIX_PATH` to
the SDK prefix and run `uv build --wheel`. The translator consumes textual
MLIR on stdin and emits the result on stdout.
