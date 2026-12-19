# Contributing to mantle

Thanks for your interest! mantle is an early-stage research mesher, so the most valuable contributions right now are:

1. **Test geometries.** Public STL files that break current meshers (or mantle). Open a *Geometry / benchmark request* issue.
2. **Bug reports** with the summary mantle prints and the failing `checkMesh` lines.
3. **Code**: see the open issues and the roadmap in the README.

## Building and testing

```bash
cd rcore
cargo build --release
cargo test --release      # must pass, and the build must have 0 warnings
```

The Rust core has **no external dependencies** (std only); please keep it that way unless discussed in an issue first.

## Branches

- **`main`** is the stable branch. It only receives merges from `develop`, after the regression matrix and the wing suite show no
  new invalid cells. Each such merge is tagged as a release.
- **`develop`** is the integration branch. **Open every pull request against `develop`.**
- Work on a short-lived feature branch (one topic, e.g. `fan-margin`), then open a pull request into `develop`.

## Conventions

- Keep changes focused; one topic per pull request.
- New Python script versions get a new filename (`*_v2.py`), so earlier results stay reproducible.
- Every claim about mesh quality should come with numbers: `checkMesh` verdict, non-positive cell count, minimum scaled Jacobian, and, where relevant, a solver run (OpenFOAM or SU2).
- Generated meshes and solver output stay out of git (see `.gitignore`).

## License and Contributor License Agreement

mantle is licensed under [Apache-2.0](LICENSE). Before your first pull request can be merged, please read the
[Contributor License Agreement](CLA.md) and sign it by ticking the CLA box at the bottom of the pull request template, or by
adding this comment to your pull request:

> I have read the mantle CLA (version 1.0) and I agree to its terms. I am signing as an individual.

You keep the copyright in your work, and every accepted contribution stays available under Apache-2.0. Contributing on behalf of
an employer? See section 9 of the CLA.
