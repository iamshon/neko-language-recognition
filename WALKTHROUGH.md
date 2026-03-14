# NekoDB

**A local-first toolkit that starts useful on day one and adapts to your cat over time.**

```
pip install nekodb
nekodb setup               # Download AVES encoder (~400MB, one-time)
nekodb init "Mochi"        # Register your cat
nekodb listen              # Start recording — detects meows automatically
nekodb show                # See your cat's vocal patterns
nekodb similar 0032        # Find meows that sound like meow #0032
nekodb tag 0032 "hungry"   # Teach NekoDB what that meow meant
nekodb predict             # Live prediction based on what you've taught
```

> After `nekodb setup`, no network connection is required. Everything runs locally.

---

## Quickstart (5 minutes)

```python
import nekodb

# Register your cat
cat = nekodb.Cat("Mochi")

# Record and detect meows
with nekodb.Listener(cat) as mic:
    for meow in mic.stream():
        # Every detected meow is automatically:
        #   - isolated from background noise
        #   - embedded into a feature vector
        #   - stored locally in SQLite

        # Day 1: population prior gives a rough guess
        print(meow.guess)   # → "food_context (62%)"

        # As you label more meows, predictions adapt to YOUR cat
        meow.tag("hungry")  # optional — improves future predictions
```

```python
# Explore your cat's vocal patterns
cat.show_map()          # 2D scatter of all recorded meows
cat.find_similar(32)    # Meows that sound like #32
cat.stats()             # Daily frequency, hourly patterns
```

---

## Why This Exists

Cats don't have a shared language.
This is not intuition — it's what the research shows.

- Domestic cats developed meowing specifically for humans, not for other cats (Nicastro, 2002)
- Each cat-owner pair co-creates a unique vocal "dialect" through repeated interaction — a process called **ontogenetic ritualisation** (Schötz, 2017)
- Meow individuality is low (63.2% ID accuracy) because meows prioritize **flexibility over consistency** (Scientific Reports, 2025)
- Rising pitch → food-related contexts; falling pitch → distress (Schötz, 2014)

**Implication:** Generic "cat translators" cannot work. The only viable approach is **population prior + per-cat adaptation**.

NekoDB ships a general model trained on public cat vocalization datasets. On day one, it gives rough guesses. As you label your cat's meows, it learns your cat's specific patterns.

Full references: [Section 10](#10-references)

---

## v1 Scope

**v1 does these things:**
- Detect cat vocalizations from continuous audio
- Extract acoustic features + neural embeddings
- Store everything locally (SQLite)
- Show similarity between meows ("these sound alike")
- Accept user labels and adapt predictions to your cat
- Visualize vocal patterns over time

**v1 does NOT do these things (reserved for future versions):**
- Health monitoring / anomaly alerts
- Veterinary reports
- Cloud sync
- Real-time "translation"
- Mobile app

---

## 1. Architecture Overview

```
Audio In ──> Cat-VAD ──> Feature Extraction ──> Storage ──> Learning ──> Prediction
               │               │                  │            │             │
          "Is this a      Acoustic feats      SQLite DB    Population    "Probably
           cat meow?"    + AVES embedding                 prior +        hungry"
                                                          per-cat
                                                          adaptation
```

### Design Principles

| Principle | Implementation |
|-----------|---------------|
| Useful on day one | Population prior from public datasets |
| Gets smarter over time | Per-cat prototypical learning with user labels |
| Local-first | All data in local SQLite. Network only for initial model download (`nekodb setup`) |
| Minimal dependencies | PyTorch ecosystem only. No TensorFlow |
| Honest confidence | Never claim "translation". Show confidence scores |
| Research-grade internals | Full acoustic feature extraction for analysis |

---

## 2. Layer 0: Cat Voice Activity Detection (Cat-VAD)

### Purpose

Isolate cat vocalizations from continuous audio.

### 2.1 Audio Specification

```
Sample rate:  16 kHz
  Rationale:  Cat F0 range is 208-1000 Hz (Nicastro, 2004)
              Harmonics extend to ~6 kHz
              16 kHz → Nyquist at 8 kHz — sufficient coverage
              Matches AVES / HuBERT input expectation
Bit depth:    16-bit signed integer
Channels:     Mono
```

### 2.2 Two-Stage Detection

#### Stage A: Energy-Based Candidate Detection (always running, lightweight)

```python
# Pseudocode
frame_length = 25ms   # 400 samples @ 16kHz
hop_length   = 10ms   # 160 samples

for each frame:
    energy = RMS(frame)
    threshold = rolling_mean(energy, window=5s) * alpha   # alpha ∈ [2.0, 3.0]
    if energy > threshold:
        mark_as_candidate()

# Post-processing
merge_gaps_shorter_than(100ms)
discard_segments_shorter_than(50ms)
add_padding(before=50ms, after=100ms)
```

#### Stage B: Cat vs. Not-Cat Classification

This is the one place where a generic model is correct — "is this a cat?" is species-level, not individual-level.

```
Model:       AVES encoder (shared with Layer 1) + linear classifier head
             → No separate TensorFlow dependency. Single model serves dual purpose.

Positive training data (cat):
  - AudioSet "Meow" category: 3,964 clips
  - AudioSet "Purr" category: 543 clips
  - CatMeows (Zenodo): 440 samples
  - ESC-50 cat class: 40 samples

Negative / hard-negative training data (not cat):
  - ESC-50 non-cat classes: 1,960 samples
    → Includes dog bark, rooster, rain, clock tick, etc.
  - AudioSet household hard-negatives (curated subset):
    → Human speech (the #1 confusion source in homes)
    → Television / music playback
    → Dog bark / whine (closest animal confuser)
    → Infant crying (similar frequency range to cat)
    → Door sounds, dishes, kitchen noise
    → ~5,000 clips, balanced across categories
  - FSD50K domestic environment sounds: ~2,000 clips
    → Specifically: Speech, Domestic_sounds, Musical_instrument

Positive:negative ratio: ~1:2 (prevents false-positive bias)

Target (clip-level):
  Recall > 98%, Precision > 85%

Target (stream-level):
  False positives: < 2 per hour of continuous home audio
  Missed sessions: < 5% of cat vocal sessions in long-form recording

Evaluation:
  Clip-level:   5-fold cross-validation + held-out test set
                Precision specifically measured on hard-negatives
  Stream-level: Construct 1-hour synthetic home audio tracks by mixing:
                - Cat vocalizations (random intervals, 5-20 per hour)
                - Continuous household background (TV, speech, kitchen)
                - Hard-negative events (dog bark, infant cry, door slam)
                Measure: false_positives_per_hour, session_recall
                At least 10 synthetic hours evaluated
                README reports both clip-level and stream-level metrics
```

**Design note:** Previous version proposed YAMNet (TensorFlow). We now use the AVES encoder for both VAD classification and embedding extraction, eliminating the PyTorch + TensorFlow split. Previous version also lacked a negative corpus specification — the primary real-world failure mode is household noise being misclassified as cat vocalizations.

### 2.3 Session Grouping

Consecutive meows within a time window form a session (contextual unit).

```
Session
├── Segment 1: "nya"      (0.3s)
│     gap: 0.8s
├── Segment 2: "nyaaa"    (0.9s)
│     gap: 1.2s
├── Segment 3: "nya'"     (0.2s)
└── metadata:
    ├── segment_count: 3
    ├── total_duration: 4.4s
    ├── inter_segment_gaps: [0.8s, 1.2s]
    └── timestamp: ISO 8601

Session split threshold: 5 seconds (initial default, tunable)
```

### 2.4 Output Schema

```python
@dataclass
class Segment:
    audio: np.ndarray        # int16, 16kHz
    start_time: float
    end_time: float
    duration: float
    cat_confidence: float    # 0-1, from Stage B

@dataclass
class VocalEvent:
    session_id: str
    segments: list[Segment]
    timestamp: datetime
```

---

## 3. Layer 1: Feature Extraction

### Design Decision: Two Extraction Paths

```
Raw audio ──┬──> Path A: Classical acoustic features  (~1 KB/segment)
            │        Interpretable. "Pitch was high." "Duration was long."
            │
            └──> Path B: AVES neural embedding          (~3 KB/segment)
                     High-dimensional. Better for ML. Opaque.

Both are persisted. Raw audio is kept for a configurable retention period.
```

### 3.1 Path A: Classical Acoustic Features

Selected based on features proven discriminative in cat vocalization research.

#### Spectral Features

```python
import librosa

mfcc = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=13)
mfcc_delta = librosa.feature.delta(mfcc)
mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=16000)
spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=16000)
spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=16000)
```

#### Prosodic Features — Most discriminative per Schötz (2014, 2019)

```python
f0, voiced_flag, voiced_probs = librosa.pyin(
    audio, fmin=100, fmax=2000, sr=16000
)

f0_mean = np.nanmean(f0)
f0_max = np.nanmax(f0)
f0_range = f0_max - np.nanmin(f0[f0 > 0])
f0_std = np.nanstd(f0)

# F0 contour direction (Schötz: rising → food, falling → distress)
f0_start = np.nanmean(f0[:len(f0)//4])
f0_end = np.nanmean(f0[-len(f0)//4:])
f0_contour = f0_end - f0_start   # positive = rising, negative = falling
```

#### Temporal Features

```python
duration = len(audio) / sr
rms = librosa.feature.rms(y=audio, frame_length=400, hop_length=160)
```

#### Voice Quality

```python
hnr = compute_hnr(audio, sr=16000)   # Harmonic-to-noise ratio
jitter = compute_jitter(f0)           # F0 micro-variation
shimmer = compute_shimmer(audio)      # Amplitude micro-variation
```

#### Aggregation to Fixed-Length Vector

```python
def summarize(feature_matrix: np.ndarray) -> np.ndarray:
    """(n_features, T) → (n_features * 5,) fixed-length vector"""
    stats = []
    for row in feature_matrix:
        stats.extend([
            np.mean(row), np.std(row),
            np.min(row), np.max(row),
            np.median(row),
        ])
    return np.array(stats)

# Final classical feature vector: ~200 dimensions
```

#### Output Schema

```json
{
  "f0": {"mean": 420.5, "max": 680.2, "range": 370.1, "contour": 0.72},
  "temporal": {"duration": 0.45, "attack_time": 0.08},
  "spectral": {"centroid": 1250.0, "bandwidth": 800.0, "rolloff": 3200.0},
  "voice_quality": {"hnr": 12.5, "jitter": 0.023, "shimmer": 0.15},
  "energy": {"rms_mean": 0.12, "rms_max": 0.35},
  "mfcc_summary": [273 values]
}
```

### 3.2 Path B: AVES Neural Embedding

#### Model Selection

| Model | Params | Output | Cat suitability | Individual recognition |
|-------|--------|--------|-----------------|----------------------|
| **AVES** | ~95M | 768d | Best — pretrained on animal audio | Proven on marmosets (Idiap 2023) |
| HuBERT-base | ~95M | 768d | Good — cat freq overlaps speech | Strong speaker verification |
| BEiT (ViT) | ~86M | 768d | 96.95% on CatMeows | Untested |

**Choice: AVES (primary), HuBERT-base (fallback)**

```
Rationale:
1. AVES is pretrained on FSD50K + AudioSet + VGGSound (animal audio domain)
2. HuBERT-based, so human speech knowledge transfers
3. Marmoset caller ID without fine-tuning (Idiap, 2023) → likely works for cats
4. Earth Species Project maintains it actively
5. Single model serves both VAD and embedding — no dependency split
```

#### Embedding Extraction

```python
import torch
import torchaudio

class AVESEmbedder:
    def __init__(self, model_name: str = "earthspecies/aves-base"):
        self.model = load_aves_model(model_name)
        self.model.eval()

    @torch.no_grad()
    def embed(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Audio segment → 1536-dim embedding vector"""
        waveform = torch.from_numpy(audio).float().unsqueeze(0)
        frame_embeddings = self.model(waveform)   # (1, T, 768)

        # Mean + std pooling → fixed 1536-dim
        mean_pool = frame_embeddings.mean(dim=1)  # (1, 768)
        std_pool = frame_embeddings.std(dim=1)    # (1, 768)

        return torch.cat([mean_pool, std_pool], dim=-1).squeeze().numpy()
```

**Size: ~3 KB/segment (1536 × float16 = 3072 bytes)**

### 3.3 Storage Budget

```
Per segment:
  Path A metadata:     ~1 KB
  Path B embedding:    ~3 KB
  Session metadata:    ~0.2 KB
  User label:          ~0.1 KB
  ─────────────────────────
  Total:               ~4.3 KB / segment

At 100 meows/day:      430 KB / day
Per year:              ~155 MB
  → Comfortably fits on any device
```

### 3.4 Raw Audio Retention

```
Development phase (until algorithm stabilizes):
  → Keep all raw audio
  → 100 meows/day × 0.5s × 16kHz × 2 bytes = ~1.6 MB/day = ~580 MB/year

Post-stabilization:
  → Configurable retention (default: 30 days)
  → User can opt to keep all
```

---

## 4. Layer 2: Population Prior + Per-Cat Adaptation

### Core Insight

Previous design was "individual-only from scratch". This was scientifically correct but practically wrong — users see nothing useful until 30+ samples are labeled.

**New approach:** Ship a population-level model. Adapt it per-cat with user feedback.

```
Day 1:    Population prior → "food_context (62%)"
                              Based on patterns from 21 cats in public datasets.

Day 7:    Population prior + 20 labeled meows from YOUR cat
          → "food_context (74%)" — adapting to Mochi's specific patterns

Month 1:  Per-cat model dominates
          → "food_context (89%)" + user-created labels like "play_with_me"

          Population prior still handles novel/rare vocalizations
```

### 4.1 Population Prior (ships with the library)

#### Label Space: Derived from Data, Not Invented

The canonical label set is built bottom-up from what public datasets actually annotate.
Labels that cannot be grounded in training data are excluded from v1.

```
Source dataset → Original labels → Canonical mapping
─────────────────────────────────────────────────────
CatMeows       "waiting_for_food"   → food_context
(Zenodo)       "isolation"          → isolation_distress
               "brushing"           → handling_response

Cat Sound V2   "Resting"            → resting
(Zenodo)       "Happy"              → positive_arousal
               "Warning"            → warning
               "Angry"              → warning       (merged)
               "Defending"          → warning       (merged)
               "Fighting"           → agonistic
               "Hunting Mind"       → aroused_alert
               "Paining"            → pain_distress
               "Mating"             → (excluded — rare, indoor cats unlikely)
               "Mother Call"        → (excluded — need kitten context)
```

v1 canonical labels (6 labels — each backed by training data):

| Canonical | Sources | Sample count |
|-----------|---------|-------------|
| food_context | CatMeows + Cat Sound V2 | ~180 |
| isolation_distress | CatMeows | ~140 |
| handling_response | CatMeows | ~120 |
| warning | Cat Sound V2 (Warning + Angry + Defending) | ~300+ |
| pain_distress | Cat Sound V2 (Paining) | ~100+ |
| positive_arousal | Cat Sound V2 (Happy + Resting) | ~200+ |

Labels explicitly deferred to v2+ (insufficient training data in v1):
- greeting, territorial, mating, mother_call, idle

```python
class PopulationPrior:
    """
    General cat vocalization model.
    Provides baseline predictions before per-cat adaptation.

    Architecture: Linear probe on frozen AVES embeddings
    Training: Supervised on merged public datasets with verified label mapping

    Evaluation protocol (to prevent dataset-condition leakage):
      1. Leave-one-cat-out CV on CatMeows (21 cats → 21 folds)
         → Ensures model learns behavior, not individual recording conditions
      2. Cross-dataset validation: train on CatMeows → test on Cat Sound V2 (and vice versa)
         → Ensures model doesn't learn dataset-specific recording environments
      3. Per-label accuracy reported separately with both protocols
         → Labels tied to a single dataset (e.g. isolation_distress = CatMeows only)
           will show cross-dataset accuracy as N/A with explicit note
      4. README publishes BOTH within-dataset CV and cross-dataset scores
         → Readers can judge generalization gap themselves
    """

    # v1: only labels grounded in available training data
    CANONICAL_LABELS = [
        "food_context",        # CatMeows "waiting_for_food"
        "isolation_distress",  # CatMeows "isolation"
        "handling_response",   # CatMeows "brushing"
        "warning",             # Cat Sound V2: Warning + Angry + Defending
        "pain_distress",       # Cat Sound V2: Paining
        "positive_arousal",    # Cat Sound V2: Happy + Resting
    ]

    def __init__(self):
        self.classifier = LinearClassifier(
            input_dim=1536,
            n_classes=len(self.CANONICAL_LABELS)
        )
        self.load_pretrained_weights()

    def predict(self, embedding: np.ndarray) -> list[tuple[str, float]]:
        """Returns [(label, probability), ...] sorted by probability"""
        logits = self.classifier(embedding)
        probs = softmax(logits)
        return sorted(
            zip(self.CANONICAL_LABELS, probs),
            key=lambda x: -x[1]
        )
```

**Note:** Users can create additional canonical labels beyond these 6 via `nekodb tag`. Per-cat labels are not constrained by the population prior — they extend it.

### 4.2 Per-Cat Adaptation (grows with user labels)

Uses a prototypical network that starts from population prototypes and shifts toward user-specific patterns.

```python
class PerCatModel:
    """
    Per-cat adaptation via prototypical learning.

    Starts from population prior prototypes.
    User labels gradually shift prototypes toward this specific cat.
    """

    def __init__(self, population_prior: PopulationPrior):
        # Initialize prototypes from population prior
        self.prototypes = population_prior.get_prototypes()
        self.user_samples = {}   # {canonical_label: [EmbeddingSample]}
        self.label_registry = LabelRegistry()

    def predict(self, embedding: np.ndarray) -> list[tuple[str, float]]:
        """
        Predict using interpolated prototypes.

        alpha = min(n_user_samples / ADAPTATION_THRESHOLD, 1.0)
        effective_prototype = (1 - alpha) * population_prototype + alpha * user_prototype

        When user has 0 samples: pure population prior
        When user has ADAPTATION_THRESHOLD+ samples: pure per-cat
        """
        predictions = []
        for label, pop_proto in self.prototypes.items():
            if label in self.user_samples and len(self.user_samples[label]) >= 3:
                user_proto = self._compute_user_prototype(label)
                n = len(self.user_samples[label])
                alpha = min(n / self.ADAPTATION_THRESHOLD, 1.0)
                effective = (1 - alpha) * pop_proto + alpha * user_proto
            else:
                effective = pop_proto

            sim = cosine_similarity(embedding, effective)
            predictions.append((label, sim))

        return softmax_normalize(predictions)

    def label(self, embedding: np.ndarray, user_label: str, timestamp: datetime):
        """
        User labels a meow. Resolves user_label to canonical label,
        stores the sample, and updates the prototype.

        This is the library API — always non-interactive.
        Raises UnknownLabelError if user_label cannot be resolved.
        CLI wraps this with interactive prompts before calling.
        """
        canonical = self.label_registry.resolve(user_label, interactive=False)
        sample = EmbeddingSample(
            vector=embedding,
            timestamp=timestamp,
            weight=1.0
        )

        if canonical not in self.user_samples:
            self.user_samples[canonical] = []
        self.user_samples[canonical].append(sample)

        # Prototype is recomputed lazily on next predict()

    def _compute_user_prototype(self, label: str) -> np.ndarray:
        """Weighted mean of user samples with time decay"""
        samples = self.user_samples[label]
        weights = self._apply_time_decay(samples)
        embeddings = np.array([s.vector for s in samples])
        return np.average(embeddings, axis=0, weights=weights)

    ADAPTATION_THRESHOLD = 30  # samples per label before per-cat fully dominates
```

### 4.3 Label Registry (Canonical + Alias)

Addresses the problem where "hungry", "ごはん", "food", "メシ" would fragment into separate classes.

```python
class LabelRegistry:
    """
    Maps user-provided labels to canonical labels.

    Canonical labels are the internal representation.
    User aliases are free-text strings that map to canonicals.
    Users can create new canonical labels for cat-specific behaviors.
    """

    def __init__(self):
        # Aliases map to the 6 canonical labels grounded in training data
        self.canonical_to_aliases = {
            "food_context": {"hungry", "food", "ごはん", "ご飯", "メシ", "腹減った", "feed me"},
            "isolation_distress": {"lonely", "寂しい", "留守番", "alone"},
            "handling_response": {"brushing", "触った", "grooming", "抱っこ"},
            "warning": {"angry", "怒り", "威嚇", "不満", "嫌", "upset"},
            "pain_distress": {"pain", "痛い", "hurt", "不調"},
            "positive_arousal": {"happy", "嬉しい", "ご機嫌", "play", "遊び"},
        }
        self.alias_to_canonical = self._build_reverse_map()

    def resolve(self, user_label: str, interactive: bool = True) -> str:
        """
        Resolve user input to canonical label.
        1. Exact match in alias map → return canonical
        2. Fuzzy match (edit distance > 0.8) → suggest, require confirmation
        3. No match → NEVER auto-create. Require explicit user action.

        In non-interactive mode (API), step 2-3 raise UnknownLabelError.
        In interactive mode (CLI), prompt the user to choose.
        """
        normalized = user_label.strip().lower()

        # Step 1: exact match
        if normalized in self.alias_to_canonical:
            return self.alias_to_canonical[normalized]

        # Step 2: fuzzy match — suggest but require confirmation
        closest = self._fuzzy_match(normalized)
        if closest and closest.score > 0.8:
            if interactive:
                # CLI prompt: "Did you mean 'food_context'? (y/n/new)"
                return self._prompt_fuzzy_confirm(normalized, closest)
            else:
                raise UnknownLabelError(
                    f"Unknown label '{user_label}'. "
                    f"Did you mean '{closest.canonical}'? "
                    f"Use add_alias('{user_label}', '{closest.canonical}') to confirm."
                )

        # Step 3: no match — require explicit creation
        if interactive:
            # CLI prompt: "Create new label 'xyz'? Or map to existing? [list shown]"
            return self._prompt_new_or_map(normalized)
        else:
            raise UnknownLabelError(
                f"Unknown label '{user_label}'. "
                f"Existing labels: {list(self.canonical_to_aliases.keys())}. "
                f"Use create_label('{user_label}') to create a new canonical label."
            )

    def create_label(self, canonical: str):
        """Explicitly create a new canonical label. Never called implicitly."""
        if canonical in self.canonical_to_aliases:
            raise ValueError(f"Label '{canonical}' already exists")
        self.canonical_to_aliases[canonical] = {canonical}
        self.alias_to_canonical[canonical] = canonical

    def add_alias(self, alias: str, canonical: str):
        """User explicitly maps an alias to a canonical label"""
        self.canonical_to_aliases[canonical].add(alias.lower())
        self.alias_to_canonical[alias.lower()] = canonical

    def merge(self, source: str, target: str):
        """Merge two canonical labels into one"""
        # Reassign all samples and aliases from source to target
        ...

    def split(self, canonical: str, new_label: str, sample_ids: list[int]):
        """Split a canonical label by moving specific samples to a new label"""
        ...
```

### 4.4 Time Decay

Older samples contribute less to the prototype, reflecting vocal changes over time.

```python
def _apply_time_decay(self, samples: list[EmbeddingSample]) -> np.ndarray:
    """
    weight = base_weight × 0.5^(days_elapsed / half_life)

    Half-life varies by cat age:
      Kitten  (< 1 year):  30 days  — voice changes rapidly
      Adult   (1-10 years): 180 days — slow drift
      Senior  (> 10 years): 90 days  — monitor for changes
    """
    now = datetime.now()
    half_life = self._get_half_life()

    weights = np.array([
        s.weight * (0.5 ** ((now - s.timestamp).days / half_life))
        for s in samples
    ])

    return weights / weights.sum()  # normalize
```

### 4.5 Similarity Search (v1 primary interface)

Instead of claiming clusters (which are unstable with < 30 samples), v1 focuses on **similarity** — a simpler and more honest interface.

```python
class SimilaritySearch:
    """
    "These meows sound alike" — no cluster claims, no translation claims.
    Just cosine similarity on AVES embeddings.
    """

    def find_similar(self, query_id: int, top_k: int = 10) -> list[SimilarMeow]:
        query_embedding = self.db.get_embedding(query_id)
        all_embeddings = self.db.get_all_embeddings()

        similarities = cosine_similarity(query_embedding, all_embeddings)
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        return [
            SimilarMeow(
                id=idx,
                similarity=similarities[idx],
                timestamp=self.db.get_timestamp(idx),
                label=self.db.get_label(idx),  # may be None
            )
            for idx in top_indices
        ]
```

**Why this matters:**
- Works from day 1 with just 2 meows
- Never shows unstable cluster boundaries
- Users naturally discover patterns: "Oh, meows #3, #12, #28 all sound similar — and they were all before feeding time"
- Organic path to labeling

---

## 5. Context Features (v1 scope: minimal)

v1 includes only context features that are **automatically available** — no user input required, no permissions required.

```python
@dataclass
class ContextFeatures:
    """v1 context: only what we can compute without user input"""
    hour_sin: float              # sin(2π × hour/24)
    hour_cos: float              # cos(2π × hour/24)
    minutes_since_last_meow: float
    meow_count_last_30min: int
    session_position: int        # Nth meow in current session

    def to_vector(self) -> np.ndarray:
        return np.array([
            self.hour_sin,
            self.hour_cos,
            np.log1p(self.minutes_since_last_meow),
            np.log1p(self.meow_count_last_30min),
            self.session_position / 10.0,
        ])
```

**Explicitly deferred to v2+:**
- `minutes_since_last_meal` (requires user input or IoT integration)
- `is_home_alone` (requires location permission)
- Any sensor/camera integration

---

## 6. Storage: SQLite

Single SQLite database per cat. No JSON/Parquet/NPZ scatter.

### 6.1 Schema

```sql
-- Cat profile
CREATE TABLE cat (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    breed TEXT,
    birth_date TEXT,
    created_at TEXT NOT NULL
);

-- Individual meow segments
CREATE TABLE segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    cat_confidence REAL NOT NULL,

    -- Path A: classical features (JSON blob)
    acoustic_features TEXT NOT NULL,

    -- Path B: AVES embedding (binary blob)
    embedding BLOB NOT NULL,

    -- User label (nullable — unlabeled until user tags it)
    canonical_label TEXT,
    user_label_raw TEXT,
    label_confidence REAL,
    labeled_at TEXT,

    -- Context at time of recording
    context TEXT NOT NULL,

    -- Raw audio path (nullable — deleted after retention period)
    audio_path TEXT
);

-- Session grouping
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    segment_count INTEGER NOT NULL,
    total_duration_ms INTEGER NOT NULL,
    inter_segment_gaps TEXT   -- JSON array of gap durations
);

-- Label registry
CREATE TABLE label_aliases (
    alias TEXT PRIMARY KEY,
    canonical TEXT NOT NULL
);

-- Prototypes (per-cat learned representations)
CREATE TABLE prototypes (
    canonical_label TEXT PRIMARY KEY,
    prototype_vector BLOB NOT NULL,
    sample_count INTEGER NOT NULL,
    last_updated TEXT NOT NULL,
    source TEXT NOT NULL  -- 'population' | 'adapted' | 'user_only'
);

-- Schema version for migrations
CREATE TABLE schema_version (
    version INTEGER PRIMARY KEY
);

-- Indexes
CREATE INDEX idx_segments_timestamp ON segments(timestamp);
CREATE INDEX idx_segments_session ON segments(session_id);
CREATE INDEX idx_segments_label ON segments(canonical_label);
```

### 6.2 File Layout

```
~/.nekodb/
├── config.toml                 # Global settings
├── models/
│   ├── aves_base.pt           # AVES encoder (downloaded via `nekodb setup`)
│   ├── cat_vad_head.pt        # Cat-VAD classifier head (ships with package, ~1MB)
│   └── population_prior.pt   # Population prior weights (ships with package, ~1MB)
│
└── cats/
    └── mochi/
        ├── nekodb.sqlite3     # Single source of truth
        └── audio/             # Raw audio (auto-cleaned by retention policy)
            ├── 2026-03-14_08-32-15.wav
            └── ...
```

### 6.3 Why SQLite

- **Crash-safe**: WAL mode handles concurrent reads/writes
- **Schema evolution**: version table + migration scripts
- **Single file**: Easy backup, easy transfer
- **Query-friendly**: `SELECT * FROM segments WHERE canonical_label = 'food_request' ORDER BY timestamp`
- **Blob support**: Embeddings stored as binary blobs (no serialization overhead)
- **Battle-tested**: SQLite handles this scale trivially

---

## 7. CLI Interface

```bash
# Setup
nekodb setup                             # Download AVES model (~400MB, one-time)
nekodb init "Mochi"                     # Create a new cat profile
nekodb init "Mochi" --breed "Calico" --birth "2024-06-15"

# Recording
nekodb listen                            # Start listening (Ctrl+C to stop)
nekodb listen --duration 1h              # Listen for 1 hour
nekodb listen --device 2                 # Use specific audio device

# Exploring
nekodb show                              # Show all recorded meows (table)
nekodb show --last 24h                   # Last 24 hours only
nekodb show 42                           # Details of meow #42
nekodb similar 42                        # Find meows similar to #42
nekodb similar 42 --play                 # Find and play similar meows
nekodb play 42                           # Play meow #42 audio

# Labeling
nekodb tag 42 "hungry"                   # Label meow #42
nekodb tag 42 43 44 "hungry"             # Bulk label
nekodb tags                              # Show all labels and counts
nekodb merge "hungry" "food"             # Merge two labels

# Analysis
nekodb stats                             # Summary statistics
nekodb stats --plot                      # With visualizations
nekodb map                               # 2D scatter plot of all meows

# Prediction
nekodb predict                           # Live prediction mode

# Data management
nekodb export mochi_data.json            # Export all data
nekodb cleanup --keep-audio 30d          # Delete audio older than 30 days
```

---

## 8. Dependency Strategy

### v1 Dependencies (minimal)

```toml
[project]
dependencies = [
    "torch >= 2.0",
    "torchaudio >= 2.0",
    "librosa >= 0.10",
    "numpy >= 1.24",
    "click >= 8.0",          # CLI framework
    "rich >= 13.0",          # Terminal UI
    "sounddevice >= 0.4",    # Audio I/O
]

[project.optional-dependencies]
viz = [
    "matplotlib >= 3.7",
    "umap-learn >= 0.5",     # Only for visualization, not for prediction
]
```

### What was removed and why

| Removed | Reason |
|---------|--------|
| `tensorflow-hub` / `tflite-runtime` | AVES (PyTorch) handles both VAD and embedding |
| `opensmile` | C++ dependency, install issues. librosa covers our needs |
| `transformers` | Direct AVES checkpoint loading via torch, no HF dependency |
| `hdbscan` | v1 uses similarity search, not clustering. UMAP only for viz |
| `pandas` / `pyarrow` | SQLite + numpy is sufficient |
| `plotly` | matplotlib for optional viz |
| `scikit-learn` | Only cosine similarity needed — numpy handles it |
| `crepe` | librosa.pyin is sufficient for F0 |

### Install Experience

```bash
pip install nekodb                # Core — detect, record, label, predict
pip install nekodb[viz]           # + visualization (matplotlib, umap)
```

**Target: `pip install nekodb` completes in < 60 seconds on a clean environment.**

---

## 9. Development Roadmap

### v0.1: "Hello Meow" (4-5 weeks)

**Goal: `pip install nekodb && nekodb setup && nekodb listen` works. A person can record their cat, explore results, and see published benchmarks proving the system works.**

This is the public launch version. Everything below this line ships.

```
[Week 1]
  [ ] Project scaffolding (pyproject.toml, CI, pytest, pre-commit)
  [ ] README with demo GIF, quickstart, and scientific context
  [ ] Contributing guide (ships with v0.1 — community needs a door from day one)
  [ ] AVES model loading + embedding extraction
  [ ] CLI: nekodb setup (model download with progress bar)

[Week 2]
  [ ] Cat-VAD: energy gate + AVES classifier head
  [ ] Cat-VAD: negative corpus curation (ESC-50 + AudioSet household subset)
  [ ] Cat-VAD benchmark: clip-level (Recall/Precision) + stream-level (FP/hr, session recall)
  [ ] Segmentation + session grouping
  [ ] Classical feature extraction (librosa)

[Week 3]
  [ ] SQLite storage layer (schema, insert, query, migrations)
  [ ] CLI: nekodb init, nekodb listen, nekodb show
  [ ] Similarity search (cosine on embeddings)
  [ ] Population prior: dataset curation pipeline (CatMeows + Cat Sound V2 → 6 canonical labels)
  [ ] Population prior: train + evaluate linear probe
  [ ] Population prior benchmark: leave-one-cat-out CV + cross-dataset validation (published in README)

[Week 4]
  [ ] CLI: nekodb similar, nekodb tag, nekodb predict
  [ ] Label registry (canonical + alias + merge, no auto-creation)
  [ ] Per-cat prototypical adaptation
  [ ] Time decay
  [ ] Context features (time-of-day, frequency)
  [ ] CLI: nekodb stats, nekodb map (optional viz)

[Week 5]
  [ ] Sample audio files for testing without a cat
  [ ] End-to-end integration test
  [ ] Jupyter notebook walkthrough
  [ ] Published benchmark: Cat-VAD (clip + stream) + population prior (LOCO-CV + cross-dataset) + adaptation curve
  [ ] README finalization (benchmarks, demo, install, quickstart)
```

### v0.2: Real-World Validation (2-3 weeks)

```
  [ ] Real-cat evaluation (3+ cats, 2+ weeks each)
  [ ] Benchmark: population prior accuracy vs. adapted accuracy vs. sample count
  [ ] Performance optimization (batch embedding, lazy loading)
  [ ] Community feedback incorporation
```

### v0.3+: Future Directions (not committed)

```
  Anomaly detection ("unusual vocal patterns")
  Growth tracking (voice changes over time)
  Multi-cat household support
  Mobile companion app
  Cloud sync (opt-in)
  Community dataset contribution (opt-in, anonymized)
  Purr analysis (higher individual ID accuracy per research)
```

---

## 10. References

### Cat Vocalization Research

1. Moelk, M. (1944). "Vocalizing in the House-Cat." *American Journal of Psychology*. — First systematic classification of 16 cat vocal patterns
2. Nicastro, N. (2002). "Perceptual and Acoustic Evidence for Species-Level Differences in Meow Vocalizations." *J. Comparative Psychology*. — Domestic vs. wild cat vocal comparison
3. Nicastro, N. (2003). "Classification of Domestic Cat Vocalizations by Naive and Experienced Human Listeners." *J. Comparative Psychology*. — Human classification accuracy experiment
4. McComb, K. et al. (2009). "The Cry Embedded Within the Purr." *Current Biology*. — Solicitation purr with embedded 380Hz cry
5. Schötz, S. (2014). "A Study of Human Perception of Intonation in Domestic Cat Meows." *Speech Prosody*. — Rising F0 = food, falling F0 = distress
6. Schötz, S. et al. (2017). "Phonetic Characteristics of Domestic Cat Vocalisations." Meowsic Project. — Phonetic classification of cat vocalizations
7. Schötz, S. (2019). "Melody Matters." — F0 patterns across 6 contexts and 4 mental states
8. Yeon, S.C. et al. (2020). "Feline Vocal Communication." *J. Veterinary Science*. — Comprehensive review of 21 vocalization types
9. "What's in a Meow?" (2020). *MDPI Animals*. — 237 listeners, classification difficulty demonstrated
10. "Meows encode less individual information than purrs" (2025). *Scientific Reports*. — Meow ID 63.2% vs. purr 84.6%

### ML / Deep Learning

11. Ntalampiras, S. (2018). "Cat Sound Classification Using Deep Neural Nets." *Applied Sciences*. — Transfer learning, 91.13% accuracy
12. Ntalampiras, S. et al. (2019). "Automatic Classification of Cat Vocalizations." *Animals*. — MFCC + temporal modulation
13. "Cat Vocalizations: Vision Transformer" (2024). *Applied Acoustics*. — BEiT, 96.95% accuracy
14. "JL-TFMSFNet: Cat Sound Emotion Recognition" (2024). *Expert Systems*. — 94.43% accuracy

### Bioacoustics Foundation

15. AVES (2023). Earth Species Project. — Animal vocalization encoder, self-supervised
16. animal2vec + MeerKAT (2024). Max Planck. — Individual ID via self-supervised learning
17. Perch 2.0 (2025). Google DeepMind. — Bioacoustic classification at scale
18. "Crossing the Species Divide" (2025). — Speech model transfer to animal sounds
19. "Can SSL Representations Distinguish Animal Callers?" (2023). Idiap. — HuBERT for marmoset caller ID
20. AVEX (2025, ICLR 2026). Earth Species Project. — Optimal training recipe for bioacoustic encoders
21. Snell, J. et al. (2017). "Prototypical Networks for Few-shot Learning." *NeurIPS*. — Foundation for per-cat adaptation

### Datasets

22. CatMeows. Zenodo. DOI:10.5281/zenodo.4008297. — 440 samples, 21 cats, 2 breeds
23. Cat Sound Classification V2. Zenodo. DOI:10.5281/zenodo.4724180. — 10 emotion classes
24. ESC-50. GitHub. — 50-class environmental sounds, includes cat
25. Google AudioSet. — 3,964 cat annotations
