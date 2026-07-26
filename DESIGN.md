---
version: 1.0.0
name: CPHT Mono 1996
source: Inspired by getdesign dell-1996, adapted for refinery decision support
status: PROJECT_REFERENCE

primitives:
  color:
    black: "#000000"
    ink: "#111111"
    graphite: "#3f3f3f"
    mid: "#6b6b6b"
    line: "#a3a3a3"
    wash: "#e5e5e5"
    paper: "#f5f5f5"
    white: "#ffffff"
  spacing:
    1: 4px
    2: 8px
    3: 12px
    4: 16px
    6: 24px
    8: 32px
    10: 40px
    12: 48px
  radius:
    square: 0px
    seal: 9999px
  border:
    hairline: 1px
    strong: 2px
    frame: 6px
  duration:
    fast: 150ms
    normal: 200ms

semantic:
  color:
    background: "{primitives.color.paper}"
    surface: "{primitives.color.white}"
    foreground: "{primitives.color.ink}"
    muted: "{primitives.color.wash}"
    muted-foreground: "{primitives.color.graphite}"
    border: "{primitives.color.black}"
    focus: "{primitives.color.black}"
    inverse: "{primitives.color.black}"
    inverse-foreground: "{primitives.color.white}"
  typography:
    display: "Arial Black, Helvetica, Arial, sans-serif"
    ui: "Helvetica, Arial, sans-serif"
    numeric: "SFMono-Regular, Menlo, Consolas, monospace"
    evidence: "Times New Roman, Times, serif"
  status:
    # Status is never encoded by color alone. Every state requires a text label,
    # symbol/pattern and accessible name.
    approved: "solid 2px black + APPROVED"
    candidate: "double 3px black + CANDIDATE"
    investigate: "dashed 2px black + INVESTIGATE"
    unavailable: "dotted 1px #6b6b6b + NO DATA"
    constraint: "solid 4px black + CONSTRAINT"

components:
  page-frame:
    background: "{semantic.color.surface}"
    border: "{primitives.border.frame} solid {semantic.color.border}"
    radius: "{primitives.radius.square}"
  top-banner:
    background: "{semantic.color.inverse}"
    color: "{semantic.color.inverse-foreground}"
    minHeight: 56px
    padding: "12px 16px"
  ribbon-card:
    background: "{semantic.color.surface}"
    border: "{primitives.border.strong} solid {semantic.color.border}"
    titleBackground: "{semantic.color.inverse}"
    titleColor: "{semantic.color.inverse-foreground}"
    radius: "{primitives.radius.square}"
  metric-cell:
    background: "{semantic.color.surface}"
    border: "{primitives.border.hairline} solid {semantic.color.border}"
    valueFont: "{semantic.typography.numeric}"
  evidence-stamp:
    border: "double 3px {semantic.color.border}"
    font: "{semantic.typography.numeric}"
    labels: [APPROVED, CANDIDATE, ASSUMPTION, STALE]
  button-primary:
    background: "{semantic.color.inverse}"
    color: "{semantic.color.inverse-foreground}"
    border: "2px solid {semantic.color.border}"
    minHeight: 44px
    radius: "{primitives.radius.square}"
  button-secondary:
    background: "{semantic.color.surface}"
    color: "{semantic.color.foreground}"
    border: "2px solid {semantic.color.border}"
    minHeight: 44px
    radius: "{primitives.radius.square}"
  data-table:
    headerBackground: "{semantic.color.inverse}"
    headerColor: "{semantic.color.inverse-foreground}"
    rowBorder: "1px solid {semantic.color.border}"
    numericAlignment: right
---

# CPHT Mono 1996

## Intent

A monochrome industrial decision-support language derived from the strongest parts of Dell's 1996 catalog UI: a literal black page frame, square ribbon cards, dense information, hard borders and direct typography. It is an adaptation, not a reproduction. Decorative stickers and catalog colors are replaced by engineering stamps, confidence labels, line patterns and traceable evidence.

The interface must answer four questions in this order: **What changed? Why do we believe it? What is the consequence? What decision is safe now?** Every recommendation remains read-only and must expose method status, evidence, uncertainty, data timestamp and approval state.

## Visual principles

1. **Black frame, white canvas.** No gradients, glass, soft shadows or decorative color.
2. **Dense but segmented.** Use 1–2 px rules, inverted black title bands and 4/8 px spacing rhythm.
3. **Numbers look measured.** Temperatures, duty, flow, money and confidence intervals use tabular monospace numerals with units attached.
4. **Confidence is structural.** Solid/double/dashed/dotted borders plus explicit labels; never color alone.
5. **One decision pole per view.** A single black action/recommendation block summarizes the next engineering decision. It must not imply automatic control.
6. **Evidence before action.** A recommendation without accepted model coverage, current data and identifiable operating mode becomes `INVESTIGATE`, not `CLEAN NOW`.

## Typography

- Display: Arial Black, 28–40 px, uppercase only for major section bands.
- UI headings: Helvetica/Arial Bold, 16–22 px.
- Body and labels: Helvetica/Arial, 13–16 px, minimum 14 px for operational text.
- Numeric values: SF Mono/Menlo/Consolas, tabular, 12–28 px depending on hierarchy.
- Evidence notes: Times New Roman may be used sparingly for quoted engineering basis or references, never for controls or dense tables.

## Layout

- Desktop: 6 px outer frame, max content width 1600 px, 12-column grid.
- Tablet: 4 px frame, two-column metric grids, horizontal scroll only for tables/flowsheets.
- Mobile: 2 px frame, one column, sticky summary permitted; all controls at least 44×44 px.
- Long-form text remains below 72 characters per line.
- Fixed/sticky navigation must not cover scroll content.

## Operational status language

| State | Visual treatment | Meaning |
|---|---|---|
| `APPROVED` | solid 2 px border | Engineering source and approval record exist |
| `CANDIDATE` | double 3 px border | Model/output is reviewable but not operational truth |
| `ASSUMPTION` | dashed 2 px border | Uses unapproved limit, cost or physical assumption |
| `INVESTIGATE` | diagonal hatch + dashed border | Evidence is conflicting, stale or low-confidence |
| `NO DATA` | dotted border | Required measurement/artifact is absent |
| `CONSTRAINT` | 4 px border + `!` glyph | Current/forecast furnace margin is limiting |

## Core components

### Top banner
Black strip containing product title, snapshot timestamp, run ID and a visible `READ-ONLY DECISION SUPPORT` stamp. Do not show plant logos unless official approved assets are available.

### Ribbon card
White body with black inverted title. Use for `NETWORK`, `EVIDENCE`, `CONSEQUENCE`, `ACTION`, and `ASSUMPTIONS`. Card bounds must never move on hover/press.

### HX row
Shows HX ID, branch/position, observed degradation, expected-clean delta-T, marginal CIT recovery, confidence and feasibility. A status glyph and label are mandatory. Selecting the row reveals lineage rather than immediately implying a cleaning action.

### Recommendation block
Contains: recommended action, earliest safe window, predicted CIT range, fuel/cost range, feasibility, binding constraint, confidence, evidence IDs and required human reviewer. If any acceptance gate fails, action text must switch to `INVESTIGATE — DO NOT SCHEDULE`.

### Interaction matrix
Pairwise matrix displays joint recovery and interaction residual:
`interaction = joint recovery − gain(A) − gain(B)`.
Use hatch density and signed numeric labels, not a heat-map color scale.

## Interaction and accessibility

- Use semantic buttons/links; icon-only controls require labels.
- Visible 2 px focus ring with 2 px offset.
- Press feedback uses background inversion or opacity only; no scaling/layout shift.
- Respect `prefers-reduced-motion`; all information remains available without animation.
- WCAG AA contrast is mandatory. Since the palette is monochrome, check gray text on white independently.
- Charts require line styles/markers and direct labels so they remain readable in grayscale and print.

## Do

- Keep the hard black frame and square card geometry.
- Attach units and basis to every engineering number.
- Label CANDIDATE/ASSUMPTION outputs prominently.
- Show measured, expected-clean and counterfactual values together.
- Surface stale/missing snapshot conditions before recommendations.
- Use physical topology and joint simulation for multi-HX benefits.

## Do not

- Do not use color as a status channel.
- Do not add gradients, glass, soft shadows, rounded cards or decorative emoji.
- Do not call a model `accurate` without an acceptance metric and baseline comparison.
- Do not add single-HX gains to estimate a multi-HX plan.
- Do not let scenario results overwrite the immutable published snapshot.
- Do not imply DCS write-back, automatic control or approved plant limits.
