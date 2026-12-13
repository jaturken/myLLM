# myLLM Constitution

## Core Principles

### I. Learning-First, Book-Faithful

The project exists to reproduce and understand the internals of GPT-style language models, following
Sebastian Raschka's *Build a Large Language Model (From Scratch)*.

- Model, tokenization, training and finetuning logic MUST follow the book's algorithms unless a
  documented reason says otherwise.
- Every deviation from the book (packaging layout, TensorFlow-free checkpoint loading, added
  features) MUST be recorded in the feature's spec or in the README.
- Code MUST be readable before it is clever. Core model mechanics MUST NOT be hidden behind
  high-level frameworks (e.g., Hugging Face Transformers, Lightning).

**Rationale**: the value of the project is in seeing how the mechanics work. A framework that
hides them defeats the purpose.

### II. Modular Package Structure

All reusable logic MUST live in `src/myllm/`, organized by concern (`core/` for building blocks,
`pretrained/` for weight loading, `finetuning/<task>/` for finetuning tasks).

- A new feature MUST go into its own module or subpackage.
- Circular imports between packages MUST NOT be introduced.
- CLI and entry-point conventions are intentionally not governed yet; they MAY be added by amendment.

**Rationale**: concern-based modules keep chapters of the book separable and let each one be
tested in isolation.

### III. Test-Backed Changes (NON-NEGOTIABLE)

Every new public function or class MUST ship with pytest tests in `tests/` in the same change.

- Tests MUST use tiny configurations and MUST run on CPU in seconds without network access.
- Tests that need large artifacts (e.g., real GPT-2 weights) MUST be opt-in, controlled by an
  environment variable, and skipped by default.
- `uv run pytest` MUST pass on `master` at all times.

**Rationale**: a learning project drifts silently when code changes without checks. Fast, offline
tests keep the feedback loop short.

### IV. Reproducibility & Determinism

- Training and evaluation code MUST accept explicit seed and device arguments.
- Modules MUST NOT depend on hidden global state (e.g., implicit global RNG or global device).
- The default device MUST fall back to CPU when no accelerator is available.
- Shape and dtype assumptions MUST be either asserted at runtime or covered by a test.

**Rationale**: loss curves and generated samples are only comparable across runs if the inputs
to each run are controlled.

### V. Provenance & License Integrity

Every source file MUST be classified as one of the following:

- **Book-derived**: an initial port of Raschka's code, including files later edited or moved.
  Such a file MUST keep the existing Raschka/Apache-2.0 attribution header unchanged. When it is
  modified, a line `# Modified by <owner>, <year>: <what changed>` MUST be added below the header.
  When code is split or moved, the header MUST be copied into every new file that still contains
  book-derived code.
- **Diverged**: a file that was once book-derived. It MAY drop the Raschka header only when no
  book-derived expression remains in it. The decision MUST be recorded in the commit message as
  `no longer derived from book: <reason>`. This is judged per file, not per feature.
- **Original**: a file written without book code. It MUST NOT carry the Raschka header. It MAY
  carry a project copyright line.

Additional rules:

- When the provenance of a file is unclear, the Raschka header MUST be kept.
- `LICENSE.txt` (Apache-2.0) MUST NOT be removed or altered.
- Third-party code or data MUST have a license compatible with Apache-2.0, and that license MUST
  be noted in the README.

**Rationale**: Apache-2.0 requires attribution and notice of modifications for derivative works.
Ideas and algorithms are not protected expression, but copied code and text are, so the header
decision follows what actually remains in each file. This section is not legal advice.

### VI. Minimal, Pinned Dependencies

- Runtime dependencies MUST be limited to `torch`, `tiktoken`, `tqdm`, `numpy` and `pandas`.
- Any new dependency MUST be justified in the plan's Complexity Tracking section.
- TensorFlow MUST NOT be added as a dependency.
- Dependency management MUST use `uv`. `uv.lock` MUST be committed. The Python version MUST match
  `.python-version`.

**Rationale**: a small, well-understood dependency set keeps the code's behavior explainable and
the environment reproducible.

### VII. Documentation Stays Truthful

- README sections for status, layout and usage MUST be updated in the same change as the feature
  they describe.
- Docstrings MUST state tensor shapes and units wherever they are not obvious from the signature.
- The README "Not implemented yet" list MUST be accurate at every merge.

**Rationale**: this is a learning project. Documentation that lags behind the code misleads the
reader, who is usually the author months later.

## Additional Constraints

- **Artifacts**: model weights, datasets, checkpoints, `.env` files and credentials MUST NOT be
  committed. `models/` and `data/` MUST remain gitignored.
- **Downloads**: downloads MUST use HTTPS, MUST verify expected file names and sizes where
  feasible, and MUST write only inside the project directory.
- **Safe loading**: `torch.load` MUST be called with `weights_only=True`. `pickle`, `eval` and
  `exec` MUST NOT be applied to downloaded content.
- **Portability**: Linux, Windows and Apple Silicon macOS MUST be supported. Intel macOS is out of
  scope. Hard-coded absolute paths MUST NOT appear in code; use `pathlib` relative to the project.
- **Hardware**: all examples and tests MUST run on a laptop CPU. GPU use MAY be supported but MUST
  NOT be required.

## Development Workflow & Quality Gates

- **Process**: features follow the Spec Kit flow: specify → clarify → plan → tasks → implement
  (with analyze and converge as needed). Each plan's Constitution Check MUST cite the principles
  above that apply to the feature.
- **Branches and PRs**: one feature per branch. Changes MUST reach `master` through a pull request.
  Direct pushes to `master` MUST NOT be made.
- **Commits**: commit messages MUST be imperative and scoped (e.g., `finetuning: add accuracy
  metric`).
- **Merge gates**, all required:
  1. `uv run pytest` passes.
  2. The provenance and header rule (Principle V) is respected for every touched file.
  3. The README is updated where the feature changes status, layout or usage (Principle VII).
  4. No new dependency is added without a Complexity Tracking justification (Principle VI).

## Governance

- This constitution supersedes other practices in the repository where they conflict.
- Amendments MUST be made through `/speckit-constitution`. Each amendment MUST produce a Sync
  Impact Report and MUST update the version line below.
- Versioning follows semantic versioning:
  - **MAJOR**: a principle is removed or redefined in a backward-incompatible way.
  - **MINOR**: a principle or section is added, or existing guidance is materially expanded.
  - **PATCH**: wording, typo or clarification changes with no change in meaning.
- Every plan and every merge review MUST verify compliance with this constitution. A violation MUST
  either be fixed or be justified in the plan's Complexity Tracking section.

**Version**: 1.0.0 | **Ratified**: 2026-12-13 | **Last Amended**: 2026-12-13
