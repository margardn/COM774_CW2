# COM774 CW2 — Model Card

## Model identification

- Model: IT Incident Resolution Time Prediction
- Approved version: com774-incident-resolution:1
- Algorithm: Decision Tree Regressor
- Criterion: absolute_error
- Maximum depth: 8
- Minimum samples per leaf: 50
- Random state: 42

## Intended use

Predict the total resolution duration of an IT incident
in hours, using information available at observation time.

The model is intended to support human decisions about
incident planning, workload and resource allocation.

It must not be used as a guaranteed resolution deadline,
an automatic SLA commitment or an employee performance score.

## Dataset and provenance

Amaral, C., Fantinato, M., & Peres, S. (2018).
Incident management process enriched event log [Dataset].
UCI Machine Learning Repository.
https://doi.org/10.24432/C57S4H

Licence: Creative Commons Attribution 4.0 International.

The original dataset contains 141,712 events representing
24,918 incidents. The source describes the data as anonymised.

The CW1 preparation pipeline converted event-level records
into incident-level observations for regression.

Training incidents: 16,958.
Final test incidents: 4,579.

## Model inputs

- Contact type
- Location
- Category
- Subcategory
- Symptom
- Impact
- Urgency
- Assignment group
- Observation delay in hours

Outcome timestamps are excluded from prediction inputs.

## Evaluation

Original final test results:

| Metric | Baseline | Approved model |
|---|---:|---:|
| MAE (hours) | 134.7794 | 125.6170 |
| RMSE (hours) | 455.9723 | 444.2454 |
| R2 | -0.0617 | -0.0078 |

MAE improved by approximately 6.8% against the baseline.

However, absolute prediction errors remain substantial,
and negative R2 indicates weak predictive performance.

## Monitoring and retraining

Historical replay detected drift in six of nine predictors.

Retraining used 1,785 additional incidents whose resolution
outcomes were available at the simulated checkpoint.

The challenger achieved a 0.23% MAE improvement over the
champion on 2,290 later historical incidents.

The automated MAE gate accepted the challenger, but RMSE
and R2 deteriorated slightly. The approved model was retained.

## Limitations

- Historical data originates from one organisation.
- Generalisation to other organisations is unverified.
- Long-running incidents contribute to substantial errors.
- Unresolved and otherwise excluded incidents may introduce bias.
- Location and assignment group may encode organisational bias.
- Fairness across affected groups has not been established.
- The model does not provide calibrated uncertainty intervals.
- Monitoring and retraining were historical simulations.
- Replay data had previously been used for evaluation.
- No genuinely new independent production data was evaluated.

## Deployment status

Azure ML and Docker deployments were successfully demonstrated.

The Azure endpoint was subsequently removed to control costs.
Registered model version 1 was preserved.

The challenger is experimental and has not been promoted.
