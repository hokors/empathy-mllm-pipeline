# Annotation Guidelines and Coding Scheme

**Project:** EMPATHY Group 6 — Comparing MLLMs on Emotion and Intensity Recognition in Philippine Political Street Interviews  
**Annotators:** 5 Filipino- and English-fluent team members (`Enzo`, `Karl`, `Hayden`, `Ryan`, `Dustine`)

---

## 1. Purpose and Scope

Because the curated dataset consists of archival Philippine political street interviews (vox-pop clips) sourced from public Facebook and TikTok videos, subject self-reports are not available. Ground truth is therefore established through **multi-rater observer annotation** followed by **group consensus adjudication**.

- **Total Segmented Clips:** 73 fixed 10-second non-overlapping segments (49 Facebook across 5 videos; 24 TikTok across 5 videos).
- **Final Valid Evaluation Set:** **69 clips** (46 Facebook, 23 TikTok), after excluding 4 segments (`FB5_seg07`, `FB6_seg09`, `FB8_seg13`, `TT2_seg11`) that lacked usable speech or were truncated end fragments.

---

## 2. Emotion Taxonomy (Plutchik's 32-Label Wheel)

Annotators select **exactly one label** per clip from Plutchik's 32-label taxonomy (24 single-petal labels across 3 intensity rings + 8 primary dyads).

### A. 24 Petal Labels (8 Emotion Families × 3 Intensity Levels)

| Petal ID | Emotion Family | Level 1 (Mild) | Level 2 (Moderate) | Level 3 (Intense) |
| :---: | --- | --- | --- | --- |
| 0 | **Joy** | `serenity` | `joy` | `ecstasy` |
| 1 | **Trust** | `acceptance` | `trust` | `admiration` |
| 2 | **Fear** | `apprehension` | `fear` | `terror` |
| 3 | **Surprise** | `distraction` | `surprise` | `amazement` |
| 4 | **Sadness** | `pensiveness` | `sadness` | `grief` |
| 5 | **Disgust** | `boredom` | `disgust` | `loathing` |
| 6 | **Anger** | `annoyance` | `anger` | `rage` |
| 7 | **Anticipation** | `interest` | `anticipation` | `vigilance` |

### B. 8 Primary Dyads (Adjacent Petal Pairs — No Intensity Level)

| Dyad Label | Component Petals | Brief Cue Description |
| --- | --- | --- |
| `optimism` | Anticipation + Joy | Hopeful, positive expectation toward a future outcome or leader |
| `love` | Joy + Trust | Warm affection, strong loyalty, or heartfelt endorsement |
| `submission` | Trust + Fear | Deference, compliance, or hesitant yielding to authority |
| `awe` | Fear + Surprise | Overwhelmed amazement or stunned reverence |
| `disapproval` | Surprise + Sadness | Dismay, disappointment, or shocked rejection of a situation |
| `remorse` | Sadness + Disgust | Regret, bitter disappointment, or moral heaviness |
| `contempt` | Disgust + Anger | Scorn, disdain, or sharp moral criticism directed at a figure/action |
| `aggressiveness` | Anger + Anticipation | Confrontational, forceful, or combative stance |

---

## 3. Step-by-Step Labeling Procedure

1. **Full Multimodal Review:** Watch each 10-second clip with **both video and audio enabled** before assigning a label. Consider three cue channels jointly:
   - **Verbal (Taglish/Filipino speech):** Word choice, grievances, endorsements, rhetorical jabs, and filler expressions.
   - **Acoustic (Voice):** Pitch shifts, volume spikes, sighs, sarcasm, hesitation, and speaking pace.
   - **Visual (Face & Body):** Facial expressions, eye rolls, frowns, smirks, posture, and hand gestures.
2. **Cultural Display Rule Awareness:** Do not interpret facial cues in isolation. In Philippine political street interviews, speakers frequently smile politely or chuckle nervously (*ngiting-alangan*) due to *hiya* (social restraint) or *pakikisama* (social smoothness) even while expressing frustration, apprehension, or contempt. Always weigh facial expressions against spoken meaning and vocal tone.
3. **Choosing Intensity vs. Dyads:**
   - If one emotion family clearly dominates, select the intensity ring (**Level 1 Mild**, **Level 2 Moderate**, or **Level 3 Intense**) that best matches the speaker's strength of expression.
   - If two adjacent emotion families are clearly co-present (e.g., anger + disgust during harsh criticism → `contempt`; joy + anticipation during hopeful endorsement → `optimism`), select the corresponding **dyad**.
4. **Exclusion Criteria (`EXCLUDED`):** Mark a segment `EXCLUDED` if:
   - No intelligible speech is present (e.g., silent end-cards or background-only frames: `FB6_seg09`, `FB8_seg13`).
   - The segment is a brief closing or cut-off tail clip too short to express a meaningful affective stance (`FB5_seg07`, `TT2_seg11`).

---

## 4. Consensus Resolution and Reliability

1. **Independent Pass:** All five annotators independently labeled every clip in the Facebook and TikTok spreadsheets (`Enzo_label`, `Karl_label`, `Hayden_label`, `Ryan_label`, `Dustine_label`).
2. **Consensus Adjudication:** Clips with disagreements were reviewed together by the group to determine a single adjudicated **`final_label`** representing the most defensible multimodal reading.
3. **Pre-Consensus Agreement Summary** (computed in `evaluation/evaluate_models.py` and logged in `evaluation/08_ground_truth_and_iaa.csv`):
   - **Valid Clips:** 69 (4 excluded)
   - **Unique Labels Used in `final_label`:** 21 / 32 (20 / 69 = **29.0%** dyads; 49 / 69 single petals: 24 Level 1, 22 Level 2, 3 Level 3)
   - **Exact 32-Label Fleiss' Kappa (5 raters, 68 fully parseable clips):** `0.078`
   - **Mean Pairwise Exact Agreement:** `14.0%`
   - **Mean Pairwise Petal-Overlap Agreement:** `40.0%`
   - **Individual Rater Agreement vs. Consensus `final_label`:** 24.6%–46.4% exact (mean 36.2%); 44.9%–81.2% petal-overlap (mean 59.7%).

---

## 5. Model Scoring Rules Against Ground Truth

All MLLMs are evaluated against `final_label` using the exact same rules implemented in `evaluation/evaluate_models.py`:

- **Exact Match (`1` or `0`):** `1` only when the predicted label matches `final_label` exactly (case-insensitive).
- **Petal / Group Match (`1` or `0`):** `1` if the predicted petal set overlaps with the ground-truth petal set (a dyad counts as both of its component petals, e.g., `contempt` overlaps with `disgust` or `anger`).
- **Intensity Gap (`|Pred_Level - GT_Level|`):** Computed **only** when both prediction and ground truth are among the 24 single-petal labels **and** their petal matches. Dyads and wrong-petal predictions are marked `N/A` and excluded from the mean (with matched sample size `n` always reported).
- **Dyad Usage %:** Tracked per model and mode alongside Ground Truth's 29.0% dyad rate to ensure transparency.
