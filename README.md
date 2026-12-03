# Statistical A/B Testing & Experimentation Engine

An interactive inferential statistics and product experimentation toolkit built with **Python**, **SciPy**, **Matplotlib**, and **Streamlit** to evaluate conversion rate lifts, continuous revenue impact, confidence intervals, and pre-experiment sample size requirements.

🚀 **Live Demo:** [Try the Interactive A/B Testing Engine Here](https://oscar-ab-testing.streamlit.app/)

## System Architecture
```mermaid
flowchart LR
    A[Experiment Inputs<br/>Control vs. Variant] --> B[Inferential Engine<br/>Z-Test • Chi-Square • Welch t-Test]
    B --> C[Confidence Intervals & Power<br/>95% CI • α & 1-β Analysis]
    C --> D[Streamlit Web App<br/>Sampling Distributions & Planner]
```

## Project Structure
* `src/ab_testing.py` — Implements two-proportion Z-tests, Chi-Square contingency tests, Welch's two-sample t-tests for unequal variances, statistical power calculations, and minimum detectable effect (MDE) sample size planning.
* `app.py` — Multi-tab Streamlit web application featuring live sampling distribution curves, revenue lift evaluation, and an interactive sample size calculator.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Dual Metric Support:** Handles both binary conversion funnels (pooled Z-test & Chi-Square) and skewed continuous monetization metrics like ARPU (Welch's t-test with Welch–Satterthwaite degrees of freedom).
* **Rigorous Uncertainty Quantification:** Reports exact p-values, 95% confidence intervals for absolute lift, and achieved statistical power to prevent false-positive rollouts.
* **Pre-Experiment Power Analysis:** Computes required per-variant sample sizes before launch based on baseline conversion rate, target Minimum Detectable Effect (MDE), and desired power ($1 - \beta$).

<img width="908" height="371" alt="image" src="https://github.com/user-attachments/assets/d5ceac48-48d2-4ac0-8f51-4f6b77108f3c" />
