# Data — IBM Telco Customer Churn

- **Source:** IBM sample dataset, *Telco Customer Churn* — a widely used,
  openly redistributable benchmark for churn modelling.
- **File:** `telco_churn.csv` — 7,043 customers, 21 columns (committed here so
  the project runs out of the box).

## Target

`Churn` — `Yes` / `No`. Mapped in code to `{Yes: 1, No: 0}` so the **positive
class is a churned customer**. Base churn rate ≈ **26.5%**.

## Columns

| Group | Columns |
| ----- | ------- |
| Identifier (dropped) | `customerID` |
| Numeric | `tenure`, `MonthlyCharges`, `TotalCharges` |
| Demographic | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Services | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Account | `Contract`, `PaperlessBilling`, `PaymentMethod` |

## Known data-quality note

`TotalCharges` is stored as text and contains **11 blank values** (whitespace)
for customers with `tenure == 0` (brand-new, no charges yet). The loader coerces
the column to numeric and fills those with `0`. `SeniorCitizen` ships as `0/1`
and is mapped to `No/Yes` so it one-hot encodes cleanly with the other flags.
