# Where E002 is wrong

Average loss 0.35003. Error is actual minus predicted. With 137 segments, |z| under 3 is likely chance.

| column | segment | rows | loss | error | z |
|---|---|---|---|---|---|
| burnout_score | (5.0, 10.0] | 129988 | 0.6000 | -0.0036 | -3.9 |
| commute_minutes | (47.0, 71.0] | 129934 | 0.4009 | -0.0035 | -3.8 |
| overtime_hours_per_week | (8.6, 34.8] | 138934 | 0.4984 | -0.0033 | -3.7 |
| years_since_promotion | (1.8, 2.6] | 126580 | 0.3699 | -0.0034 | -3.7 |
| salary_hike_pct | (9.5, 11.1] | 138865 | 0.3837 | -0.0032 | -3.6 |
| monthly_income | (4909.0, 6051.0] | 140499 | 0.3633 | -0.0031 | -3.5 |
| manager_support_score | (0.999, 5.4] | 152553 | 0.5298 | -0.0029 | -3.5 |
| engagement_score | (0.999, 5.5] | 151735 | 0.5898 | -0.0029 | -3.4 |
| performance_rating | 3 | 273225 | 0.4541 | -0.0021 | -3.4 |
| business_travel_days_per_year | (6.0, 8.0] | 140267 | 0.3477 | -0.0029 | -3.3 |
| manager_support_score | (5.4, 6.3] | 130692 | 0.4253 | -0.0030 | -3.3 |
| engagement_score | (5.5, 6.2] | 131405 | 0.4608 | -0.0030 | -3.3 |
| uses_ai_tools_at_work | True | 425299 | 0.3483 | -0.0016 | -3.2 |
| work_life_balance_score | (0.999, 5.4] | 147116 | 0.5056 | -0.0027 | -3.2 |
| work_mode | Hybrid | 360070 | 0.3446 | -0.0017 | -3.1 |
| education_level | Bachelors | 411363 | 0.3512 | -0.0015 | -3.0 |
| marital_status | Married | 371193 | 0.3472 | -0.0016 | -2.9 |
| gender | Male | 370701 | 0.3510 | -0.0016 | -2.9 |
| job_level | 3 | 229405 | 0.3436 | -0.0020 | -2.9 |
| gender | Female | 322699 | 0.3491 | -0.0017 | -2.9 |
