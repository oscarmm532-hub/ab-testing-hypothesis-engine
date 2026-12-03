import numpy as np
from scipy import stats


def evaluate_conversion_ab_test(
    n_control: int,
    conv_control: int,
    n_variant: int,
    conv_variant: int,
    alpha: float = 0.05,
    two_tailed: bool = True,
):
  """Ejecuta una prueba Z de dos proporciones y Chi-Cuadrado para tasas de conversión."""
  p_c = conv_control / n_control
  p_v = conv_variant / n_variant
  abs_lift = p_v - p_c
  rel_lift = (abs_lift / p_c) * 100 if p_c > 0 else 0.0

  # Proporción combinada bajo H0
  p_pool = (conv_control + conv_variant) / (n_control + n_variant)
  se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_control + 1 / n_variant))

  z_stat = abs_lift / se_pool if se_pool > 0 else 0.0
  if two_tailed:
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    z_crit = stats.norm.ppf(1 - alpha / 2)
  else:
    p_value = 1 - stats.norm.cdf(z_stat)
    z_crit = stats.norm.ppf(1 - alpha)

  # Error estándar no combinado para intervalo de confianza de la diferencia
  se_diff = np.sqrt(
      (p_c * (1 - p_c) / n_control) + (p_v * (1 - p_v) / n_variant)
  )
  ci_low = abs_lift - z_crit * se_diff
  ci_high = abs_lift + z_crit * se_diff

  # Prueba Chi-Cuadrado de independencia (tabla de contingencia 2x2)
  contingency = np.array([
      [conv_control, n_control - conv_control],
      [conv_variant, n_variant - conv_variant],
  ])
  chi2_stat, chi2_pval, _, _ = stats.chi2_contingency(contingency, correction=False)

  # Potencia estadística alcanzada (Statistical Power)
  effect_size = abs(abs_lift) / se_diff if se_diff > 0 else 0.0
  power = 1 - stats.norm.cdf(z_crit - effect_size)

  return {
      "p_control": p_c,
      "p_variant": p_v,
      "abs_lift": abs_lift,
      "rel_lift_pct": rel_lift,
      "z_stat": z_stat,
      "p_value": p_value,
      "chi2_stat": chi2_stat,
      "chi2_pval": chi2_pval,
      "ci_low": ci_low,
      "ci_high": ci_high,
      "se_control": np.sqrt(p_c * (1 - p_c) / n_control),
      "se_variant": np.sqrt(p_v * (1 - p_v) / n_variant),
      "power": power,
      "is_significant": p_value < alpha,
  }


def evaluate_revenue_welch_ttest(
    n_control: int,
    mean_control: float,
    std_control: float,
    n_variant: int,
    mean_variant: float,
    std_variant: float,
    alpha: float = 0.05,
):
  """Ejecuta la prueba t de Welch para métricas continuas (ARPU / Ticket promedio)."""
  diff = mean_variant - mean_control
  rel_lift = (diff / mean_control) * 100 if mean_control > 0 else 0.0

  t_stat, p_value = stats.ttest_ind_from_stats(
      mean1=mean_variant,
      std1=std_variant,
      nobs1=n_variant,
      mean2=mean_control,
      std2=std_control,
      nobs2=n_control,
      equal_var=False,
  )

  se_diff = np.sqrt((std_control**2 / n_control) + (std_variant**2 / n_variant))
  # Grados de libertad de Welch-Satterthwaite
  num = ((std_control**2 / n_control) + (std_variant**2 / n_variant)) ** 2
  den = ((std_control**2 / n_control) ** 2 / (n_control - 1)) + (
      (std_variant**2 / n_variant) ** 2 / (n_variant - 1)
  )
  df = num / den
  t_crit = stats.t.ppf(1 - alpha / 2, df=df)

  return {
      "diff": diff,
      "rel_lift_pct": rel_lift,
      "t_stat": float(t_stat),
      "p_value": float(p_value),
      "ci_low": diff - t_crit * se_diff,
      "ci_high": diff + t_crit * se_diff,
      "is_significant": float(p_value) < alpha,
  }


def calculate_required_sample_size(
    baseline_rate: float,
    mde_relative_pct: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
  """Calcula el tamaño de muestra mínimo por variante (Control y Tratamiento)."""
  p1 = baseline_rate
  p2 = baseline_rate * (1 + mde_relative_pct / 100.0)
  p_bar = (p1 + p2) / 2.0

  z_alpha = stats.norm.ppf(1 - alpha / 2)
  z_beta = stats.norm.ppf(power)

  num = (
      z_alpha * np.sqrt(2 * p_bar * (1 - p_bar))
      + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
  ) ** 2
  den = (p2 - p1) ** 2
  return int(np.ceil(num / den))


if __name__ == "__main__":
  res = evaluate_conversion_ab_test(10000, 1200, 10000, 1340)
  print("Conversion A/B Test Results:", res)
  print(
      "Required Sample Size per Variant (12% baseline, +10% MDE):",
      calculate_required_sample_size(0.12, 10.0),
  )
