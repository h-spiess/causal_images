# Project Log: Representational Complexity Benchmark via `causal_images`

> Living document tracking the project goal, design decisions, and next steps. Updated as we refine the dataset hierarchy and experimental setup.

---

## 1. Research Goal

Evaluate and expose shortcomings of **representational similarity measures** for DNNs (e.g., CKA, SVCCA/PWCCA, Procrustes, RSA) — in particular, their lack of specificity (such as reporting high similarity between trained and untrained networks).

**Core Hypothesis / Testbed Idea:**
Construct a controlled sequence of synthetic image classification datasets $D_1, D_2, \dots, D_K$ that require **increasingly complex internal representations**. When DNNs $M_1, M_2, \dots, M_K$ are trained on $D_1, \dots, D_K$ (alongside an untrained baseline $M_0$), a well-behaved representational similarity measure should:
1. Preserve the **ordering** of complexity (e.g., similarity between $M_i$ and $M_j$ decreases monotonically with $|i - j|$).
2. Clearly separate **trained** models from **untrained** models, with the gap growing as task/invariance complexity increases.

**Practical Constraints & Confirmed Choices:**
- Supervised **classification** task, small number of classes (4 balanced classes per semantic level).
- **Resolution:** `64×64` (balances low compute with enough detail for multi-part shapes and textures).
- **Models:** Simple **all-convolutional networks** (from an existing separate repo; to be merged later).
  - *Design note:* Ensure composite/relational scenes fit within the network's effective receptive field at `64×64`, and verify that every trained model achieves high accuracy on its own level (so similarity differences reflect learned complexity, not underfitting).
- **Complexity axes:** Use **both** Semantic/Structural complexity (Axis A) and Nuisance/Invariance complexity (Axis B).
- **Counterfactual test sets:** Use strict counterfactuals to build paired test/probe datasets across nuisance levels (same underlying scene/class with different nuisance levels, including zero-nuisance baselines).

---

## 2. Existing Capabilities in `causal_images`

Summary of what the original repository already supports out of the box:
- **Primitives** (`causal_images/scene.py`): `CUBE`, `CYLINDER`, `CONE`, `PLANE`, `SPHERE`, `MONKEY`.
- **Composite Placement** (`causal_images/scene.py`): `set_object_relative_position` snaps objects along bounding boxes (`FRONT`, `BEHIND`, `LEFT`, `RIGHT`, `BOTTOM`, `TOP`).
- **SCM & Counterfactuals** (`causal_images/scm.py`): `SceneSCM` via `scmodels`, supporting interventions, manipulations, and counterfactual generation.
- **Camera Sampling** (`causal_images/camera.py`, `causal_images/render.py`): fixed `ORTHO`/`PERSP` poses or random object-facing poses (FOV, zoom, elevation, azimuth).
- **Lighting & Materials** (`causal_images/render.py`): fixed or shell-sampled point light (position + energy); `.blend` material library loading; collision checking (`CollisionUtility`); configurable `resolution`.
- **Extensions Needed for This Benchmark**:
  - Unified procedural textures across composite objects + HSV foreground/background contrast guardrail.
  - Procedural textured backgrounds (ground plane + backdrop/world shader).
  - Small disjoint-shape distractor primitives (`TORUS`, `MONKEY`, low-poly `ICO_SPHERE`/octahedron, 3-/4-sided pyramids) with collision & non-occlusion checks.
  - 5-pass strict counterfactual test rendering (`B0`–`B4`) and tagged training export (`nuisance_level` metadata for random or curriculum scheduling).
  - Headless Linux single-GPU (`OPTIX`/`CUDA` + CPU fallback) Cycles configuration tuned for fast `64×64` rendering.

---

## 3. Finalized Complexity Dimensions

### Axis A: Semantic / Structural Complexity (All 4 Balanced Classes, 1 → 2 → 3 Objects)
- **A1 — Single object identity (1 object, 4 classes):** `CUBE`, `SPHERE`, `CYLINDER`, `CONE`.
- **A2 — Conjunctive part binding (2 objects, 4 classes):** `{CUBE, CYLINDER}` on bottom + `{SPHERE, CONE}` on top (2×2 conjunction — neither bottom nor top alone predicts the class).
- **A3 — Support topology + role binding (3 objects, 4 classes, 100% 360° azimuth-invariant):**
  All 4 classes contain the **exact same 3 primitives** (`CUBE`, `SPHERE`, `CYLINDER`), forming a 2×2 conjunction of **topology** (3-high stack vs. 2-base pyramid) × **top-object identity** (`CUBE` vs. `CYLINDER`):
  1. Stack: `CUBE` on `SPHERE` on `CYLINDER`
  2. Stack: `CYLINDER` on `SPHERE` on `CUBE`
  3. Pyramid: `CUBE` on top of (`SPHERE` beside `CYLINDER`)
  4. Pyramid: `CYLINDER` on top of (`SPHERE` beside `CUBE`)
  - *Why this works:* Bag-of-shapes gives 25% (chance); topology/height alone gives 50%; top-object identity alone gives 50%. Unambiguous from any 360° azimuth (with moderate elevation, e.g., `15°–45°`) with no occlusion ambiguity.

### Axis B: Nuisance / Invariance Complexity (5 Strictly Additive Levels: `B0` → `B4`)
- **B0 — Canonical (Zero Nuisance):**
  - Fixed camera (`azimuth = 0°`, `elevation = 25°`, fixed zoom), fixed light, uniform neutral matte gray material, plain neutral gray background.
- **B1 — 3D Viewpoint & Lighting:**
  - Full `360°` camera azimuth, moderate elevation (`[15°, 45°]`), mild zoom jitter (`1.0–1.3×`), small center-offset jitter, and upper-hemisphere randomized lighting (position & energy).
- **B2 — Unified Object Color & Procedural Texture:**
  - **One shared procedural texture & color across the entire composite object** (so multi-part classes read as a single more complicated object), sampled from Blender shader nodes (solid, wave/stripes, checker, Voronoi, noise) + roughness/metallic, uncorrelated with class.
- **B3 — Procedural Background:**
  - Procedural textured ground plane + backdrop/world shader (no external asset downloads required).
  - *Contrast guardrail:* Enforce minimum hue/luminance separation between the object's base color (`B2`) and the background's base color (`B3`) so the object never camouflages into the background.
- **B4 — Small Disjoint-Shape Distractors:**
  - Add `1–3` smaller (`0.3–0.5×` scale) distractor objects placed outside a clear ring around the target (with collision & non-occlusion checks).
  - *Disjoint shapes:* Use shapes **never used in A1–A3** (target shapes are `CUBE`, `SPHERE`, `CYLINDER`, `CONE`). Candidate distractor primitives built into Blender: `TORUS`, `MONKEY` (Suzanne), low-poly `ICO_SPHERE`/octahedron, or 3-/4-sided pyramid (`CONE` with 3–4 vertices).

---

## 4. Experimental Design (Training vs. Counterfactual Testing)

- **Training datasets (per semantic level `A1`, `A2`, `A3`):**
  - Include all nuisance levels (`B0`–`B4`), tagged per sample with `nuisance_level` metadata.
  - Supports both **random sampling** across nuisance levels and **curriculum scheduling** (progressively unlocking `B0 → B1 → B2 → B3 → B4` by epoch in the PyTorch `DataLoader`).
  - Keeps model count very lean: **3 trained models (`A1`, `A2`, `A3`) + 1 untrained baseline** (optionally expandable to a nuisance-trained slice later if needed).
- **Test / Probe datasets (strict counterfactuals):**
  - Strictly paired across nuisance levels (`B0`, `B1`, `B2`, `B3`, `B4`) for each test instance $i$:
    - `B0`: Canonical camera, fixed light, uniform gray material, plain background.
    - `B1`: + Sampled 3D camera viewpoint & lighting (same underlying object).
    - `B2`: + Sampled unified object color/texture (same object + same `B1` camera/light).
    - `B3`: + Procedural textured background with contrast guardrail (same object + same `B1`/`B2`).
    - `B4`: + Small disjoint-shape distractors (same object + same `B1`/`B2`/`B3`).
  - *Implementation note:* Generated via a single **5-pass render per test scene** (build object → render `B0` → update camera/light → render `B1` → apply unified texture → render `B2` → enable procedural background → render `B3` → add small distractors → render `B4`), guaranteeing exact pairing and minimal overhead.

---

## 5. Headless Linux & Fast Rendering Architecture

To ensure fast, reliable rendering on a remote headless Linux machine (no X11/display):
- **Natively headless via Cycles:** Use BlenderProc's Cycles backend in background mode (`-b`), requiring no X-server (`unset DISPLAY`, no `xvfb-run`).
- **Automatic GPU/CPU selection:** Explicitly configure Cycles compute devices (`OPTIX` → `CUDA` → `CPU` fallback) via CLI flag (`--device auto|gpu|cpu`).
- **Fast `64×64` Cycles settings:** Low sample count (`16–32` samples with adaptive noise threshold) and low ray bounces (`max_bounces=2`, `diffuse_bounces=1`, `glossy_bounces=1`).
- **Reproducible remote setup:** **Single NVIDIA GPU + Conda** environment (`python=3.10`/`3.11` + modern `blenderproc`).
- **Repository structure:** Fork `causal_images`, implement and pilot-test the new generator on the `complexity-benchmark` branch, and write full generated datasets to an external directory outside the repo on the remote GPU server.

---

## 6. Roadmap / Next Steps

1. **Design & lock in the complexity ladder & training/test split** *(Done: `A1`–`A3`, `B0`–`B4`, `64×64`, counterfactual test pairs, headless Linux single-GPU Conda target).*
2. **Set up fork & branch (`complexity-benchmark`)** *(In progress: `PROJECT_PLAN.md` and `README.md` added; ready to push to fork and move to the remote GPU server).*
3. **Implement the new dataset generation module on the remote GPU server** (headless Cycles GPU config, `A1`–`A3` builders, `B0`–`B4` procedural textures/backgrounds/distractors, 5-pass counterfactual test renderer, tagged training export).
4. **Generate a small pilot batch** (e.g., 20 samples per class + counterfactual `B0`–`B4` grids) and visually inspect image quality, contrast, and render speed.
5. **Sanity-check complexity ordering empirically** (confirm all-conv network reaches high accuracy on `A1`–`A3`, while linear/untrained probes degrade monotonically).
6. **Generate full datasets outside the repo & integrate with the all-conv representational similarity codebase**.

---

## 7. Decision Log

| Date | Decision / Update |
|---|---|
| 2026-12-10 | Initialized project log after reviewing `causal_images` codebase and initial user goals. |
| 2026-12-10 | Confirmed: `64×64` resolution; both semantic & nuisance axes; strict counterfactuals for paired test sets across nuisance levels; simple all-convolutional networks (existing repo to be merged later). |
| 2026-12-10 | Caught front/back ambiguity for `LEFT`/`RIGHT` relations under free camera azimuth; revised A3 to be 360° azimuth-invariant. |
| 2026-12-10 | Designed unified 4-class, 1→2→3 object progression for Axis A (`A1` single shape → `A2` 2-part conjunction → `A3` 3-part 2×2 topology+role binding). |
| 2026-12-10 | Confirmed training vs. testing split: train with all nuisance levels (tagging `nuisance_level` per sample for optional curriculum scheduling); reserve strict counterfactual pairs (`B0`–`B4`) for test/probe sets. |
| 2026-12-10 | Finalized 5 nuisance levels (`B0`–`B4`): split distractors into `B4`; unified texture across composite objects (`B2`); procedural backgrounds (`B3`) with fg/bg color-contrast guardrail; small distractors (`B4`) using disjoint Blender primitives. |
| 2026-12-10 | Confirmed remote target (single NVIDIA GPU + Conda, headless Cycles) and fork workflow (`complexity-benchmark` branch; full datasets written outside the repo). |
