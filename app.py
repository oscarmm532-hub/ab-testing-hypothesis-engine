import os
import sys
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from ab_testing import (
    calculate_required_sample_size,
    evaluate_conversion_ab_test,
    evaluate_revenue_welch_ttest,
)

st.set_page_config(
    page_title="A/B Testing & Hypothesis Engine", page_icon="🧪", layout="wide"
)

st.title("🧪 Statistical A/B Testing & Experimentation Engine")
st.markdown(
    "Inferential statistics toolkit built with **Python**, **SciPy**, and"
    " **Streamlit** for evaluating product experiments, confidence intervals,"
    " and sample size planning."
)

tab1, tab2, tab3 = st.tabs([
    "1. Conversion Rate A/B Test (Z & Chi-Square)",
    "2. Revenue / ARPU Test (Welch's t-test)",
    "3. Sample Size Planner",
])

# --- TAB 1: CONVERSION RATE ---
with tab1:
  col_in, col_out = st.columns([1, 1.4])

  with col_in:
    st.subheader("Experiment Inputs")
    n_c = st.number_input("Control Visitors (n_A)", min_value=100, value=12000, step=500)
    conv_c = st.number_input("Control Conversions", min_value=1, value=1440, step=50)
    n_v = st.number_input("Variant Visitors (n_B)", min_value=100, value=12000, step=500)
    conv_v = st.number_input("Variant Conversions", min_value=1, value=1608, step=50)
    alpha = st.selectbox("Significance Level (α)", [0.01, 0.05, 0.10], index=1)

  with col_out:
    if conv_c > n_c or conv_v > n_v:
      st.error("Conversions cannot exceed total visitors.")
    else:
      res = evaluate_conversion_ab_test(n_c, conv_c, n_v, conv_v, alpha=alpha)

      m1, m2, m3, m4 = st.columns(4)
      m1.metric("Control CR", f"{res['p_control']*100:.2f}%")
      m2.metric(
          "Variant CR",
          f"{res['p_variant']*100:.2f}%",
          f"{res['rel_lift_pct']:+.2f}% rel. lift",
      )
      m3.metric("Z-Test p-value", f"{res['p_value']:.4f}")
      m4.metric("Statistical Power", f"{res['power']*100:.1f}%")

      if res["is_significant"]:
        st.success(
            f"**Statistically Significant Result (p = {res['p_value']:.4f} < α"
            f" = {alpha})** — Reject the null hypothesis ($H_0$). {(1-alpha)*100:.0f}% CI"
            f" for lift: **[{res['ci_low']*100:+.2f}%, {res['ci_high']*100:+.2f}%]**."
        )
      else:
        st.warning(
            f"**Not Statistically Significant (p = {res['p_value']:.4f} ≥ α ="
            f" {alpha})** — Fail to reject $H_0$. Observed lift may be due to"
            " random sampling noise."
        )

      # Gráfico de distribuciones muestrales
      fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
      x_min = min(res["p_control"] - 4 * res["se_control"], res["p_variant"] - 4 * res["se_variant"])
      x_max = max(res["p_control"] + 4 * res["se_control"], res["p_variant"] + 4 * res["se_variant"])
      x = np.linspace(max(0, x_min), min(1, x_max), 400)

      y_c = stats.norm.pdf(x, res["p_control"], res["se_control"])
      y_v = stats.norm.pdf(x, res["p_variant"], res["se_variant"])

      ax.plot(x * 100, y_c, label="Control Distribution (A)", color="#475569", linewidth=2)
      ax.fill_between(x * 100, y_c, color="#94a3b8", alpha=0.25)
      ax.plot(x * 100, y_v, label="Variant Distribution (B)", color="#2563eb", linewidth=2)
      ax.fill_between(x * 100, y_v, color="#93c5fd", alpha=0.35)

      ax.set_xlabel("Conversion Rate (%)")
      ax.set_ylabel("Probability Density")
      ax.set_title("Sampling Distributions of Conversion Rates", fontsize=11, fontweight="bold")
      ax.grid(True, linestyle="--", alpha=0.4)
      ax.legend()
      plt.tight_layout()
      st.pyplot(fig)

# --- TAB 2: REVENUE / ARPU WELCH T-TEST ---
with tab2:
  st.subheader("Continuous Metric Evaluation (Unequal Variances)")
  c1, c2 = st.columns(2)
  with c1:
    rn_c = st.number_input("Control Sample Size", min_value=30, value=5000, key="rn_c")
    rm_c = st.number_input("Control Mean Revenue ($)", min_value=0.1, value=42.50, key="rm_c")
    rs_c = st.number_input("Control Std Dev ($)", min_value=0.1, value=18.20, key="rs_c")
  with c2:
    rn_v = st.number_input("Variant Sample Size", min_value=30, value=5000, key="rn_v")
    rm_v = st.number_input("Variant Mean Revenue ($)", min_value=0.1, value=44.10, key="rm_v")
    rs_v = st.number_input("Variant Std Dev ($)", min_value=0.1, value=19.50, key="rs_v")

  w_res = evaluate_revenue_welch_ttest(rn_c, rm_c, rs_c, rn_v, rm_v, rs_v, alpha=0.05)
  wm1, wm2, wm3 = st.columns(3)
  wm1.metric("Mean Lift ($)", f"${w_res['diff']:+.2f}", f"{w_res['rel_lift_pct']:+.2f}%")
  wm2.metric("Welch t-statistic", f"{w_res['t_stat']:.3f}")
  wm3.metric("p-value", f"{w_res['p_value']:.4f}")

  if w_res["is_significant"]:
    st.success(
        f"Statistically significant revenue impact! 95% CI: **[${w_res['ci_low']:+.2f}, ${w_res['ci_high']:+.2f}]**"
    )
  else:
    st.info(
        f"No significant difference at α = 0.05. 95% CI: **[${w_res['ci_low']:+.2f}, ${w_res['ci_high']:+.2f}]**"
    )

# --- TAB 3: SAMPLE SIZE CALCULATOR ---
with tab3:
  st.subheader("Pre-Experiment Sample Size Calculator")
  s1, s2, s3 = st.columns(3)
  base_cr = s1.slider("Baseline Conversion Rate (%)", min_value=1.0, max_value=50.0, value=12.0, step=0.5)
  mde_rel = s2.slider("Minimum Detectable Effect — Relative (%)", min_value=2.0, max_value=30.0, value=10.0, step=1.0)
  target_power = s3.selectbox("Target Statistical Power (1 - β)", [0.80, 0.85, 0.90], index=0)

  req_n = calculate_required_sample_size(base_cr / 100.0, mde_rel, alpha=0.05, power=target_power)
  st.metric("Required Sample Size per Variant", f"{req_n:,} users", f"Total Experiment: {req_n*2:,} users")
