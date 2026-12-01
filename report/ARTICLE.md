# Which Open-Weight AI Models Can Actually Read Architecture and Construction Drawings

*By Johnson Shi*

Open-weight AI models that you can download and host on your own private cloud server are now fast and inexpensive enough for supervised single-sheet questions and early count spot-checks, yet nowhere near ready for unattended multi-page PDF plan review. Confidentiality still depends on your firm's normal IT security controls, which my study did not audit.

- **[Interactive Leaderboard & Cost Explorer](index.html)**
- **[In-Depth Technical Report](TECHNICAL_REPORT.md)**
- **[Full Benchmark Methodology](../METHODOLOGY.md)**

In **AEC-Open-Bench**, I tested **21 setups across 13 AI labs** on one rented private cloud server (**$4.15/hour** on demand, **$1.54/hour** reserved for 3 years). Labels like `31B` or `10B` mark model size; **fast mode** (`Fast`) answers immediately, while **step-by-step mode** (`Thinking`) writes out extra reasoning steps before answering. Eighteen setups finished; three (`MiniCPM-V 4.7`, `ERNIE 4.5 VL`, `DeepSeek-VL2`) failed to start reliably on one server ([In-Depth Technical Report](TECHNICAL_REPORT.md)).

Three findings stood out:

- **Studio speed flips the rankings.** Two slower models top uncapped accuracy, yet under a modeled one-minute single-sheet limit, a far faster contender takes first place at one-fourth the server cost.
- **Counting and geometry favor opposite modes.** Fast mode wins on floorplan counting before output space runs out, whereas step-by-step mode wins on spatial math.
- **Multi-page PDF plan review cannot run unattended.** Most setups timed out on clean sheets, and within a small sample of **1 to 5 completed clean sheets per model**, **5 of 6 finishing models** reported false errors **80% to 100% of the time**.

![Overall Architecture and Construction Score](article_charts/01_overall_score.png)

---

## Four studio tests that mirror real project work

The first three tests form the **Overall Score (out of 100)** equally, while the fourth checks **whether visual skills carry over to unfamiliar drawings**:

1. **Spatial & Drawing Q&A:** Single-sheet questions on 3D views, room layouts, routes, and architectural drawings.
2. **Floorplan Element Counting:** Counting doors, windows, rooms, bedrooms, and toilets on residential plans.
3. **Multi-Step Construction Plan Review:** Inspecting multi-page PDFs with zoom and page tools for code and coordination errors.
4. **Fresh Synthetic Room Layouts:** Measuring distances, clear openings, and paths across **80** computer-drawn metric room grids (simplified room diagrams, not full permit sets).

---

## Overall rankings and the modeled 60-second studio cutoff

Without a single-sheet time cap, Google's `Gemma 4 31B` and Meta's `Muse Glimmer 30B` lead overall, five points ahead of a second tier led by `Step3 VL 10B` (**35.3**) and `Qwen3.6 35B (Fast)`. Other setups used automatic server-side answer formatting on counting, whereas `Muse Glimmer 30B` needed the five counted field names listed in its prompt ([In-Depth Technical Report](TECHNICAL_REPORT.md)).

![What Happens When an Architect Will Only Wait 60 Seconds](article_charts/04_sixty_second_wait.png)

For interactive work, I applied a **60-second single-sheet cutoff** modeled from each model's measured response speed and answer length (not a separate live stopwatch re-run), scoring overdue single-sheet answers as zero. Multi-step PDF trials already ran under a **4-minute** baseline ceiling, inside the **5-minute** studio multi-step allowance, so PDF scores stay unchanged and single-sheet answer speed drives the flip: `Gemma 4 31B` drops from **40.4 to 18.6** (down **21.8 points**), `Muse Glimmer 30B` drops from **40.0 to 16.0** (down **24.0 points**), and `Qwen3.6 35B (Fast)` takes **#1 at 34.5**, losing zero points.

---

## Server rental cost and practical studio speed

I estimated cost per 100 drawing tasks from replayed multi-step sessions assuming half-day server busy time (raw server rental only, excluding IT, storage, and staff review). In the chart below, **upper-left is better** (higher overall score at lower cost per 100 drawing tasks).

![Overall Score vs. Estimated Cost per 100 Drawing Tasks](article_charts/02_score_vs_cost.png)

- **`Qwen3.6 35B (Fast)` leads on value.** It costs **$2.21 / 100 tasks** on demand (**$0.82** reserved), answers single sheets in **3.3s** versus **21 to 24s** for the `30B` leaders, and replays multi-step sessions in **21.5s** versus **113.8 to 114.0s** (**5.3x faster**).
- **`Step3 VL 10B` sits in the middle.** At **$4.38 / 100 tasks** on demand, it pairs solid single-sheet Q&A with moderate speed, though it falters on unfamiliar layouts.
- **Lowest-cost setups lack PDF tools.** `Llama 4 Scout`, `InternVL3.5 30B`, and `Kimi VL` cannot run PDF tools; cost figures for `Kimi VL` (**$1.06 / 100 tasks**) and `InternVL3.5 30B` (**$1.59 / 100 tasks**) use standardized **6-turn simulated sessions**.

---

## Where open-weight AI models excel and where they hit a wall

![Top Performers on Each Architecture and Construction Test](article_charts/03_four_tests_breakdown.png)

### Single-sheet spatial and drawing Q&A

On single-sheet questions, `Muse Glimmer 30B` (**72%**) and `Gemma 4 31B` (**70%**) read room relationships, 3D views, and callouts reliably enough to assist a designer checking the sheet.

### Floorplan element counting

Across **60 real floorplans tested three times each**, exact accuracy per counted item type tops out at **48%**. Getting all five counted item types right simultaneously on the same floorplan happened on only **1.1%** of graded attempts for `Gemma 4 31B` (**2 of 180 attempts**) and **2.2%** for `Muse Glimmer 30B` (**4 of 180 attempts**), so estimators must verify schedules.

![Strengths and Blind Spots Across Architecture Skills](article_charts/06_skills_heatmap.png)

### Fresh synthetic room layouts

Testing **whether visual skills carry over to unfamiliar drawings** on **fresh synthetic room layouts** (computer-drawn metric room grids, not full permit sets), `Qwen3.8 27B (8-bit)` (a compressed setup, **77%**) and `Gemma 4 31B` (**75%**) read dimensions and openings well from images. `Step3 VL 10B` drops to **23%** and `Llama 4 Scout` to **16%** on images, yet jump to **56%** and **50%** from written coordinates, pointing to visual reading on these synthetic grids as a likely bottleneck.

### Multi-step construction plan review

Mean partial-credit PDF-review scores peak at **8.4%** (`Ministral 3 14B`) and **7.4%** (`Qwen3.6 35B Thinking`), while slower setups like `Gemma 4 31B` (**2.5%**) time out mid-inspection.

---

## Fast mode versus step-by-step mode

Testing `Qwen3.6 35B` and `Qwen3.8 27B` in **fast mode** and **step-by-step mode** shows why studio tasks need matched settings.

![Fast Mode vs. Step-by-Step Mode](article_charts/05_fast_vs_thinking.png)

- **Fast mode wins on counting.** Answering immediately lifts `Qwen3.6 35B` by **+26 points** (to **41%**) and `Qwen3.8 27B` by **+15.4 percentage points**, or **+15 points** rounded (to **42.6%**), whereas step-by-step mode hits the output limit before stating totals.
- **Step-by-step mode wins on geometry.** Writing out math on **fresh synthetic room layouts** (computer-drawn metric room grids, not full permit sets) lifts `Qwen3.8 27B` by **+25 points** (to **73%**) and `Qwen3.6 35B` by **+13 points** (to **55%**).

One `Qwen3.6 35B` server can serve fast mode for lookups and counts, and step-by-step mode for clearance math.

---

## Why open-weight AI plan reviewers still need human oversight

I tested the **15** PDF-capable setups on error-free sheets and on **9** freshly edited errors planted into real drawings.

![False Alarms vs. Newly Found Errors on Construction Drawings](article_charts/07_plan_review_trust.png)

- **Clean-sheet false alarms remain high.** Nine setups never finished a clean-sheet report. Across the few clean sheets completed by the rest, `MiMo 9B` (**4 of 4**), `Qwen3.5 9B` (**3 of 3**), `Qwen3.6 35B (Thinking)` (**1 of 1**), `Step3 VL 10B` (**4 of 5**), and `Ministral 3 14B` (**4 of 5**) invented defects; only `GLM-4.6V Flash` logged **0 of 2** (**0%**) clean-sheet false alarms.
- **Planted errors show early promise.** `Qwen3.6 35B (Fast)` caught **4 of 9** (**44%**) planted errors and `Qwen3.6 35B (Thinking)` caught **3 of 9** (**33%**), useful only when a human filters out noise.

---

## How to pilot open-weight AI models safely in an AEC studio

Start on sanitized, non-client drawings with human sign-off on every output:

| Pilot Workflow | Candidate Setup | What Tests Support (Sanitized Drawings) | What Remains Unproven |
| :--- | :--- | :--- | :--- |
| **Single-Sheet Q&A & Counts** | `Qwen3.6 35B` (fast mode) | Fast, low-cost supervised lookups and rough first-pass tallies on one server. | Unchecked door, window, or fixture schedules for permit sets. |
| **Batch Sheet Q&A** | `Gemma 4 31B` | Background visual Q&A when slower answers fit and an architect verifies results. | Interactive chat or unverified multi-category schedule takeoffs. |
| **Simplified Room Geometry** | `Qwen3.8 27B` (step-by-step mode) | Supervised clearance and path math on **fresh synthetic room layouts** (computer-drawn metric room grids, not full permit sets). | Full-project code geometry on dense multi-discipline drawings. |
| **Multi-Page PDF Review** | `Ministral 3 14B` or `Qwen3.6 35B` | Internal R&D surfacing candidate coordination notes for senior triage. | Production QA/QC or unattended sign-off, given false alarms and timeouts. |

I think the next leap for open-weight AI models in AEC will come not from bigger model sizes, but from sharper fine-line perception, faster multi-page PDF tool loops, and training that rewards saying an error-free sheet is clean. Until then, piloting `Qwen3.6 35B` and `Gemma 4 31B` on sanitized studio drawings with mandatory human review offers a realistic, low-cost starting point on one server.

---

## Explore further

- **[Interactive Leaderboard & Cost Explorer](index.html):** Sort setups by overall score, modeled studio cutoff, rental plan, and workload.
- **[In-Depth Technical Report](TECHNICAL_REPORT.md):** Full tables, breakdowns, server timings, and failure analyses.
- **[Full Benchmark Methodology](../METHODOLOGY.md):** Scoring rules, formulas, and setup details.
