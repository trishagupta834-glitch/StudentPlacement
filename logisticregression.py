import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def run_logistic_regression(data, new_cgpa=None):
	"""Train and evaluate a CGPA-based placement classifier."""
	required_columns = {'cgpa', 'placement_status'}
	if not required_columns.issubset(data.columns):
		raise ValueError("The dataset must contain 'cgpa' and 'placement_status' columns.")

	model_data = data[['cgpa', 'placement_status']].copy()
	model_data['cgpa'] = pd.to_numeric(model_data['cgpa'], errors='coerce')
	model_data = model_data.dropna()
	if model_data['placement_status'].nunique() < 2:
		raise ValueError("The placement_status column must contain at least two classes.")

	X = model_data[['cgpa']]
	label_encoder = LabelEncoder()
	y = label_encoder.fit_transform(model_data['placement_status'].astype(str))

	X_train, X_test, y_train, y_test = train_test_split(
		X, y, test_size=0.20, random_state=42, stratify=y
	)

	model = LogisticRegression()
	model.fit(X_train, y_train)
	y_pred = model.predict(X_test)

	placed_label = next(
		(index for index, label in enumerate(label_encoder.classes_)
		 if label.strip().lower() == 'placed'),
		1 if len(label_encoder.classes_) == 2 else None,
	)
	result = {
		'accuracy': f"{accuracy_score(y_test, y_pred):.3f}",
		'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
		'report': classification_report(
			y_test,
			y_pred,
			labels=range(len(label_encoder.classes_)),
			target_names=label_encoder.classes_,
			zero_division=0,
		),
	}

	if new_cgpa is not None:
		new_student = pd.DataFrame({'cgpa': [float(new_cgpa)]})
		prediction = model.predict(new_student)[0]
		probability = model.predict_proba(new_student)[0]
		result.update({
			'new_cgpa': float(new_cgpa),
			'prediction': label_encoder.inverse_transform([prediction])[0],
			'probability': (
				f"{probability[placed_label] * 100:.1f}%"
				if placed_label is not None else 'Unavailable'
			),
		})

	return result
