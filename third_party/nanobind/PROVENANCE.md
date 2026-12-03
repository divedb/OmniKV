# Vendored dependency: nanobind

- **Source:** PyPI sdist `nanobind-3.1.0.tar.gz` (full source; the
  project's recommended pinning route when vendoring)
- **sha256:** `6661e3dc1434d78781ccf7913442d90361dab395c3424efadb63bbb6ddea7ea3`
- **License:** BSD-style (see LICENSE)
- **Why vendored, not a submodule:** GitHub clones of this repository
  were failing from this network at vendoring time (auth prompt / 404);
  the PyPI sdist is content-identical to the tag and hash-pinned here.
  Switching to a git submodule pinned to the same version is a
  mechanical change once the network allows it.
- **Local modifications:** removed `tests/`, `docs/`
  (development-only directories) to keep the tree lean. `ext/` is kept:
  it vendors `robin_map`, a compile-time dependency.
