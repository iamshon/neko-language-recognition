<p align="center">
  <h1 align="center">NekoDB</h1>
  <p align="center">
    <strong>A local-first toolkit that starts useful on day one and adapts to your cat over time.</strong>
  </p>
  <p align="center">
    <a href="#quickstart">Quickstart</a> &middot;
    <a href="#how-it-works">How It Works</a> &middot;
    <a href="#benchmarks">Benchmarks</a> &middot;
    <a href="#contributing">Contributing</a>
  </p>
</p>

---

Cats don't have a shared language. Each cat develops a unique vocal "dialect" with its owner through repeated interaction — a process researchers call [ontogenetic ritualisation](https://portal.research.lu.se/en/persons/susanne-schotz/). Generic "cat translators" can't work because there's nothing universal to translate.

NekoDB takes a different approach: **it ships a general model trained on public research data, then adapts to your specific cat as you use it.** Record your cat's meows, explore which ones sound alike, label what they meant, and watch predictions get more accurate over time.

Everything runs locally. No cloud. No account. Your cat's data stays on your machine.

## Quickstart

```bash
pip install nekodb
nekodb setup               # Download AVES encoder (~400MB, one-time)
nekodb init "Mochi"        # Register your cat
nekodb listen              # Start recording — detects meows automatically
```

> After `nekodb setup`, no network connection is required.

### Explore

```bash
nekodb show                # See all recorded meows
nekodb similar 32          # Find meows that sound like #32
nekodb tag 32 "hungry"     # Teach NekoDB what that meow meant
nekodb predict             # Live prediction mode
nekodb stats               # Summary statistics
```

### Python API

```python
import nekodb

cat = nekodb.Cat("Mochi")

with nekodb.Listener(cat) as mic:
    for meow in mic.stream():
        print(meow.guess)          # "food_context (62%)"
        meow.tag("hungry")         # optional — improves future predictions

cat.find_similar(32)               # Find meows similar to #32
cat.stats()                        # Daily frequency, patterns
```

## How It Works

```
Audio → Cat-VAD → Feature Extraction → Storage → Learning → Prediction
         │              │                 │          │           │
    "Is this a     MFCC + F0 +       SQLite    Population   "Probably
     cat meow?"   AVES embedding      (local)   prior +      hungry"
                                               per-cat
                                              adaptation
```

### 1. Cat Voice Activity Detection (Cat-VAD)

Two-stage pipeline isolates cat vocalizations from household audio:

- **Stage A** (always running): Energy-based candidate detection — flags audio segments louder than background
- **Stage B** (on candidates only): AVES neural classifier distinguishes cat vocalizations from speech, TV, dogs, and other household noise

### 2. Feature Extraction (dual path)

Every detected meow gets two representations:

| Path | What | Size | Purpose |
|------|------|------|---------|
| **A: Classical** | MFCC, F0/pitch, spectral shape, voice quality | ~1 KB | Interpretable features ("pitch was high") |
| **B: Neural** | AVES embedding (768-dim mean + std pooling) | ~3 KB | High-accuracy ML features |

Both are stored permanently. Raw audio is kept for a configurable period (default: 30 days).

### 3. Population Prior + Per-Cat Adaptation

**Day 1:** A general model trained on [CatMeows](https://zenodo.org/records/4008297) and [Cat Sound Classification V2](https://zenodo.org/records/4724180) provides rough predictions across 6 categories.

**Over time:** As you label your cat's meows, a per-cat [prototypical network](https://arxiv.org/abs/1703.05175) adapts to your cat's specific vocal patterns. The population prior fades as your cat's data grows.

| v1 Label | What it means | Training data source |
|----------|--------------|---------------------|
| `food_context` | Waiting for food, hunger | CatMeows |
| `isolation_distress` | Alone, separated | CatMeows |
| `handling_response` | Being brushed/held | CatMeows |
| `warning` | Angry, defensive | Cat Sound V2 |
| `pain_distress` | Pain, discomfort | Cat Sound V2 |
| `positive_arousal` | Happy, playful | Cat Sound V2 |

You can create your own labels beyond these 6 — NekoDB will learn them from your examples.

### 4. Local-First Storage

All data lives in a single SQLite database per cat (`~/.nekodb/cats/<name>/nekodb.sqlite3`). At 100 meows/day, metadata uses ~155 MB/year. Easy to back up, easy to move.

## Benchmarks

> Benchmarks will be published here once Cat-VAD and population prior training are complete. See [WALKTHROUGH.md](WALKTHROUGH.md) for evaluation protocol details.

**Planned metrics:**

| Component | Metric | Target |
|-----------|--------|--------|
| Cat-VAD (clip) | Recall / Precision | > 98% / > 85% |
| Cat-VAD (stream) | False positives per hour | < 2 |
| Cat-VAD (stream) | Missed sessions | < 5% |
| Population prior | Leave-one-cat-out accuracy | TBD |
| Population prior | Cross-dataset accuracy | TBD |
| Per-cat adaptation | Accuracy @ 30 labels | TBD |
| Per-cat adaptation | Accuracy @ 100 labels | TBD |

## What NekoDB Is Not

- **Not a translator.** Cats don't have a language to translate. NekoDB finds patterns in *your* cat's vocalizations and learns what they correlate with based on *your* observations.
- **Not a health monitor (yet).** v1 focuses on recording, exploration, and pattern learning. Health-related features are planned for future versions.
- **Not cloud-based.** All processing and storage is local. No data leaves your machine.

## Installation

```bash
pip install nekodb                # Core
pip install nekodb[viz]           # + visualization (matplotlib, umap)
```

**Requirements:**
- Python 3.10+
- ~500 MB disk (models + dependencies)
- Microphone (for real-time recording)

### Dependencies

NekoDB keeps dependencies minimal and within the PyTorch ecosystem:

| Package | Purpose |
|---------|---------|
| `torch` + `torchaudio` | AVES model, neural inference |
| `librosa` | Classical acoustic features (MFCC, F0, spectral) |
| `sounddevice` | Microphone audio capture |
| `click` | CLI framework |
| `rich` | Terminal UI |
| `numpy` | Numerical operations |

No TensorFlow. No cloud SDKs. No heavyweight ML frameworks beyond PyTorch.

## Project Structure

```
src/nekodb/
├── cat.py          # Cat object — main user-facing API
├── cli.py          # CLI commands (nekodb setup/init/listen/show/...)
├── config.py       # Settings, paths, constants
├── features.py     # Path A: classical acoustic feature extraction
├── listener.py     # Real-time audio listener with Cat-VAD
├── models.py       # Data models (Segment, VocalEvent)
├── setup.py        # Model download management
├── storage.py      # SQLite storage layer
└── vad.py          # Cat Voice Activity Detection
```

## The Science

NekoDB's design is grounded in peer-reviewed research on cat vocalizations:

- Domestic cats developed meowing **for humans, not for other cats**. Feral cats rarely meow as adults. (Nicastro, 2002)
- Each cat-owner pair co-creates a unique vocal dialect through **ontogenetic ritualisation**. (Schötz, 2017; Meowsic Project, Lund University)
- **Rising pitch** correlates with food-related contexts; **falling pitch** with distress. (Schötz, 2014)
- Meow individuality is low (63.2% ID accuracy) because meows prioritize **flexibility over consistency**. Purrs carry more individual identity (84.6%). (Scientific Reports, 2025)
- Generic translation is unreliable — 237 human listeners showed **significant disagreement** when classifying cat vocalizations. (MDPI Animals, 2020)

Full reference list with 25 papers: [WALKTHROUGH.md](WALKTHROUGH.md#10-references)

## Contributing

We welcome contributions! NekoDB is at an early stage, and there's plenty to work on.

### Quick Start for Contributors

```bash
git clone https://github.com/nekodb/nekodb.git
cd nekodb
pip install -e ".[dev]"
pytest                     # Run tests (25 tests, ~0.5s)
```

### Areas Where Help Is Needed

- **Cat-VAD Stage B**: AVES classifier head training + benchmark harness
- **Population prior**: Dataset curation pipeline, training script, cross-dataset evaluation
- **Real-cat testing**: Try NekoDB with your cat and report what works/breaks
- **Documentation**: Tutorials, Jupyter notebooks, API docs
- **Translations**: CLI messages and docs in other languages

### Guidelines

1. **Tests required.** Every new feature needs tests. Run `pytest` before submitting.
2. **Keep dependencies minimal.** Don't add new dependencies without discussion.
3. **No cloud services.** NekoDB is local-first by design.
4. **Be honest about confidence.** Never claim "translation". Show uncertainty.

## Roadmap

| Version | Focus | Status |
|---------|-------|--------|
| v0.1 | Record, explore, label, predict, benchmark | In progress |
| v0.2 | Real-cat validation, performance optimization | Planned |
| v0.3+ | Anomaly detection, growth tracking, multi-cat, mobile | Future |

See [WALKTHROUGH.md](WALKTHROUGH.md) for detailed algorithm design and development plan.

## License

MIT

---

<p align="center">
Built for cats who have something to say — and the humans trying to understand them.
</p>
