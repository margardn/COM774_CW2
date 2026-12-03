import os
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Locate the split files.
folder = Path(os.environ["PIPELINE_DATA_DIR"]).resolve() / "prepared_data"

train = pd.read_csv(folder / "train_data.csv")
test = pd.read_csv(folder / "test_data.csv")

categorical_columns = [
    "contact_type",
    "location",
    "category",
    "subcategory",
    "u_symptom",
    "impact",
    "urgency",
    "assignment_group",
]

numeric_columns = ["observation_delay_hours"]
predictors = categorical_columns + numeric_columns
target = "resolution_hours"

# Separate predictors from the value being predicted.
X_train = train[predictors].copy()
X_test = test[predictors].copy()

y_train = train[target].copy()
y_test = test[target].copy()

# Check numeric values before preprocessing.
for name, frame in [("Training", train), ("Test", test)]:
    values = frame[numeric_columns + [target]].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"{name} numeric values contain missing or infinite values.")

    if (values < 0).any():
        raise ValueError(f"{name} numeric values contain negative values.")

# Report missing categorical values before filling them.
print("--- Missing categorical values before preprocessing ---")
print(pd.DataFrame({
    "Training": X_train[categorical_columns].isna().sum(),
    "Test": X_test[categorical_columns].isna().sum(),
}).to_string())

# Replace missing categories and encode categories learned from training.
categorical_pipeline = Pipeline([
    (
        "fill_missing",
        SimpleImputer(strategy="constant", fill_value="Missing")
    ),
    (
        "encode",
        OneHotEncoder(handle_unknown="ignore")
    ),
])

# Scale the numeric predictor using training statistics.
preprocessor = ColumnTransformer(
    transformers=[
        ("categories", categorical_pipeline, categorical_columns),
        ("numeric", StandardScaler(), numeric_columns),
    ],
    sparse_threshold=1.0,
)

# Fit only on training data.
X_train_prepared = preprocessor.fit_transform(X_train)

# Apply the same fitted transformations to test data.
X_test_prepared = preprocessor.transform(X_test)

# Use compact sparse matrices for saving.
X_train_prepared = sparse.csr_matrix(X_train_prepared)
X_test_prepared = sparse.csr_matrix(X_test_prepared)

# Validate the prepared matrices.
if not np.isfinite(X_train_prepared.data).all():
    raise ValueError("Prepared training data contains invalid numbers.")

if not np.isfinite(X_test_prepared.data).all():
    raise ValueError("Prepared test data contains invalid numbers.")

if X_train_prepared.shape[1] != X_test_prepared.shape[1]:
    raise ValueError("Training and test columns do not match.")

if X_train_prepared.shape[0] != len(y_train):
    raise ValueError("Training inputs and targets do not match.")

if X_test_prepared.shape[0] != len(y_test):
    raise ValueError("Test inputs and targets do not match.")

# Record categories appearing in testing but absent from training.
print("\n--- Test values not seen in training ---")
for column in categorical_columns:
    known = set(X_train[column].fillna("Missing"))
    test_values = X_test[column].fillna("Missing")
    unseen_count = (~test_values.isin(known)).sum()
    print(f"{column}: {unseen_count:,} test rows")

# Save prepared inputs and unchanged targets.
sparse.save_npz(folder / "X_train_prepared.npz", X_train_prepared)
sparse.save_npz(folder / "X_test_prepared.npz", X_test_prepared)

y_train.to_csv(folder / "y_train.csv", index=False)
y_test.to_csv(folder / "y_test.csv", index=False)

# Save the fitted preprocessor for reuse in CW2.
joblib.dump(preprocessor, folder / "preprocessor.joblib")

# Save the names and order of the encoded columns.
feature_names = preprocessor.get_feature_names_out()

pd.DataFrame({"feature": feature_names}).to_csv(
    folder / "prepared_feature_names.csv", index=False
)

# Save a small readable preview for inspection and presentation.
pd.DataFrame(
    X_train_prepared[:5].toarray(),
    columns=feature_names
).to_csv(folder / "prepared_training_preview.csv", index=False)

print("\n--- Preprocessing results ---")
print(f"Training incidents: {X_train_prepared.shape[0]:,}")
print(f"Test incidents: {X_test_prepared.shape[0]:,}")
print(f"Original predictors: {len(predictors)}")
print(f"Prepared numeric columns: {X_train_prepared.shape[1]:,}")
print("Missing or infinite values in prepared inputs: 0")
print("Training and test column structures match.")
print("Preprocessor fitted on training data only.")
print("Targets remain in hours and have not been scaled.")
print(f"\nFiles saved in:\n{folder}")