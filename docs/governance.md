# COM774 CW2 — Governance and Responsible AI

## Data governance

The project uses a publicly available, anonymised UCI dataset
under CC BY 4.0, with attribution recorded in the model card.

The original dataset was preserved. Prepared data was
versioned and checked using SHA-256 checksums.

Chronological splitting and outcome-availability checks
were implemented to reduce temporal data leakage.

Anonymisation does not automatically establish that every
future use of operational incident data is privacy-compliant.

## Privacy and security

Prediction inputs are restricted to nine approved features.
Incident identifiers and outcome timestamps are excluded
from the prediction interface.

The project GitHub repository is private.

Azure endpoint authentication uses keys.
Credentials must not be committed to source control or
included in coursework evidence.

University Entra permissions prevented application registration
for hosted GitHub Actions OIDC authentication.

A temporary self-hosted Mac runner enabled manually triggered
continuous delivery using the existing Azure session.

The runner deregistered after one job. This limited its
lifetime but did not provide filesystem or identity isolation.

Production implementation should use a dedicated,
least-privilege workload identity and isolated runner.

## Quality assurance

- Prediction unit tests.
- Model integration tests.
- Automated quality-gate tests.
- GitHub continuous integration.
- Azure and Docker prediction-equivalence testing.
- Automated deployment smoke testing.
- Locust scalability testing.

All 15 existing local automated tests passed.
GitHub CI executes 11 unit tests and a recorded-metric gate.

The monitoring scripts were executed successfully but do not
yet have dedicated automated test coverage.

The delivery gate uses previously recorded model metrics,
not a fresh evaluation linked cryptographically to the model.

## Model lifecycle and accountability

Git, versioned Azure assets and MLflow provide traceability
for development, evaluation and model artifacts.

Data drift triggers investigation and possible retraining.

A candidate must perform at least as well as both the
champion and baseline according to the MAE quality gate.

Passing this gate does not guarantee production suitability.

Human approval and independent validation should be required
before production promotion, particularly when other metrics
deteriorate or improvements are marginal.

The original approved model was preserved.

## Monitoring limitations

Drift detection uses TVD and KS statistics with an
experimental threshold of 0.10.

The threshold is illustrative, not a validated operational
standard. Data drift does not necessarily imply accuracy loss.

Monitoring was simulated using historical data rather than
a continuously operating production monitoring service.

## Human oversight

Predictions should support, not replace, professional judgement.

Incident managers should consider severity, complexity,
business impact and uncertainty before making decisions.

Predictions must not be used as guaranteed deadlines or
as the sole basis for employee performance assessment.

## Cost and scalability governance

Azure training compute was configured with a minimum of zero
and a maximum of one instance.

The online endpoint used one Standard_DS2_v2 instance.

Load tests demonstrated increasing Azure HTTP 429 responses
under concurrent demand. Production capacity and scaling
requirements would require additional testing.

The endpoint was deleted after testing and delivery.
Deletion was verified to reduce unnecessary compute charges.
Retained resources may still incur charges.

## Academic integrity

Generative AI assistance was used for planning, technical
explanations, code development, troubleshooting,
documentation and presentation preparation.

Commands, implementation outputs, test results, model metrics
and evidence were reviewed throughout the project.

AI assistance must also be acknowledged in the submitted
coursework in accordance with university requirements.
