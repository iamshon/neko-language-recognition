# Contributing to NekoDB

Thanks for your interest in NekoDB! This guide will help you get started.

## Development Setup

```bash
git clone https://github.com/nekodb/nekodb.git
cd nekodb
pip install -e ".[dev]"
pytest                     # 25 tests, runs in ~0.5s
```

## Running Tests

```bash
pytest                     # All tests
pytest tests/test_vad.py   # Specific module
pytest -v                  # Verbose output
pytest --tb=long           # Full tracebacks
```

## Code Style

We use [ruff](https://github.com/astral-sh/ruff) for linting and formatting:

```bash
ruff check src/ tests/     # Lint
ruff format src/ tests/    # Format
```

## Making Changes

1. **Fork the repo** and create a branch from `main`
2. **Write tests** for your changes
3. **Run the full test suite** before submitting
4. **Keep PRs focused** — one feature or fix per PR
5. **Update docs** if your change affects the public API or CLI

## What to Work On

### High Priority

- **Cat-VAD Stage B**: Train an AVES-based classifier head to distinguish cat vocalizations from household noise. We need positive data (AudioSet cat clips) and hard-negative data (speech, TV, dogs, infant crying).
- **Population prior training**: Build the dataset curation pipeline that maps CatMeows and Cat Sound V2 labels to our 6 canonical labels, then train and evaluate the linear probe.
- **Benchmark harness**: Automated scripts to measure Cat-VAD recall/precision (clip-level and stream-level) and population prior accuracy (leave-one-cat-out CV + cross-dataset).

### Medium Priority

- **Listener implementation**: Wire up sounddevice for real-time audio capture → Cat-VAD → feature extraction → storage.
- **Label registry**: Canonical label + alias mapping with merge/split support.
- **Per-cat adaptation**: Prototypical network with time decay.

### Always Welcome

- Bug reports with reproduction steps
- Test coverage improvements
- Documentation and tutorials
- Real-cat testing reports
- Performance improvements

## Design Principles

Before proposing changes, please read [WALKTHROUGH.md](WALKTHROUGH.md) for the full design rationale. Key principles:

1. **Local-first**: No cloud dependencies. All data stays on the user's machine.
2. **Honest confidence**: Never claim "translation". Show uncertainty scores.
3. **Minimal dependencies**: Stay within the PyTorch ecosystem. No TensorFlow.
4. **Data-grounded labels**: Don't add labels that can't be backed by training data.
5. **Research-backed**: Cite papers when making design decisions about acoustic features or ML approaches.

## Questions?

Open an issue with the `question` label. We're happy to help you get started.
