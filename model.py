import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

def train_single_model(df, algorithm_name, features, params):
    """Train a single ML model and return metrics"""
    target = 'Label'

    if target not in df.columns:
        return None, {}

    available_features = [f for f in features if f in df.columns]

    if len(available_features) < 3:
        return None, {}

    X = df[available_features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # Check if we have at least 2 classes for training
    if len(y_train.unique()) < 2:
        return None, {"error": "Training requires at least 2 classes. The current dataset/sample only contains one class."}

    # Algorithms that need feature scaling
    needs_scaling = algorithm_name in ["K-Nearest Neighbors", "Logistic Regression", "Neural Network (MLP)"]

    # Create classifier based on selection
    if algorithm_name == "Random Forest":
        clf_core = RandomForestClassifier(
            n_estimators=params.get('n_estimators', 10),
            max_depth=params.get('max_depth', 10),
            random_state=42,
            n_jobs=-1
        )
    elif algorithm_name == "Decision Tree":
        clf_core = DecisionTreeClassifier(
            max_depth=params.get('max_depth', 10),
            random_state=42
        )
    elif algorithm_name == "Gradient Boosting":
        clf_core = GradientBoostingClassifier(
            n_estimators=params.get('n_estimators', 50),
            max_depth=params.get('max_depth', 3),
            learning_rate=params.get('learning_rate', 0.1),
            random_state=42
        )
    elif algorithm_name == "K-Nearest Neighbors":
        clf_core = KNeighborsClassifier(
            n_neighbors=params.get('n_neighbors', 5),
            n_jobs=-1
        )
    elif algorithm_name == "Logistic Regression":
        clf_core = LogisticRegression(
            max_iter=params.get('max_iter', 200),
            random_state=42,
            n_jobs=-1
        )
    elif algorithm_name == "Neural Network (MLP)":
        hidden_layers = tuple(
            [params.get('hidden_layer_size', 50)] * params.get('mlp_layers', 1)
        )
        clf_core = MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            max_iter=params.get('max_iter', 100),
            early_stopping=False,   # Disabled: np.isnan fails on string class labels
            n_iter_no_change=10,    # Iteration-based convergence check instead
            random_state=42
        )
    else:
        clf_core = RandomForestClassifier(n_estimators=10, max_depth=10, random_state=42)

    # Wrap in Pipeline with scaler for distance/gradient-based models
    if needs_scaling:
        clf = Pipeline([("scaler", StandardScaler()), ("clf", clf_core)])
    else:
        clf = clf_core

    # --- MLP FIX: encode string labels to integers before fitting ---
    # sklearn MLP early_stopping internally calls np.isnan(y_pred) which
    # fails when y contains string class names like "BENIGN", "DoS Hulk" etc.
    le = None
    y_train_fit = y_train
    y_test_fit  = y_test

    if algorithm_name == "Neural Network (MLP)":
        le = LabelEncoder()
        y_train_fit = le.fit_transform(y_train)
        y_test_fit  = le.transform(y_test)

    # Train the model
    clf.fit(X_train, y_train_fit)
    y_pred_raw = clf.predict(X_test)

    # Decode MLP predictions back to original string labels
    if le is not None:
        y_pred = le.inverse_transform(y_pred_raw)
        y_test_for_metrics = y_test   # use original strings for display
    else:
        y_pred = y_pred_raw
        y_test_for_metrics = y_test

    # Calculate metrics
    accuracy = accuracy_score(y_test_for_metrics, y_pred)

    try:
        precision = precision_score(y_test_for_metrics, y_pred, average='weighted', zero_division=0)
        recall    = recall_score(y_test_for_metrics, y_pred, average='weighted', zero_division=0)
        f1        = f1_score(y_test_for_metrics, y_pred, average='weighted', zero_division=0)
    except Exception:
        precision, recall, f1 = 0, 0, 0

    # Get feature importance
    if hasattr(clf_core, 'feature_importances_'):
        importance = clf_core.feature_importances_
        feature_importance = dict(zip(available_features, importance))
    elif hasattr(clf_core, 'coef_'):
        weights = (np.abs(clf_core.coef_[0]) if len(clf_core.coef_) == 1
                   else np.mean(np.abs(clf_core.coef_), axis=0))
        feature_importance = dict(zip(available_features, weights))
    else:
        feature_importance = {}

    unique_classes = sorted(y_test.unique())

    metrics = {
        'accuracy':           accuracy,
        'precision':          precision,
        'recall':             recall,
        'f1_score':           f1,
        'classifier':         clf,
        'X_test':             X_test,
        'y_test':             y_test,          # Always original string labels
        'label_encoder':      le,              # None for non-MLP models
        'features':           available_features,
        'feature_importance': feature_importance,
        'n_classes':          len(unique_classes)
    }

    return clf, metrics
