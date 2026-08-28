import base64
import os
from flask import Flask, render_template, request, redirect, url_for, session, send_from_directory
from werkzeug.utils import secure_filename
from config import UPLOAD_FOLDER, ALLOWED_EXTENSIONS
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import io
import pandas as pd
import seaborn as sns
from preprocessing import load_data, handle_missing_values, scale_features, encode_features
from logisticregression import run_logistic_regression
from lr import linear_regression

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SECRET_KEY'] = 'your-super-secret-key-for-sessions'

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def is_allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_working_df_and_path():
    uploaded_filepath = session.get('uploaded_filepath')
    if not uploaded_filepath or not os.path.exists(uploaded_filepath):
        return None, None, redirect(url_for('upload_csv'))

    working_filepath = session.get('working_filepath')
    if not working_filepath or not os.path.exists(working_filepath):
        df_original = load_data(uploaded_filepath)
        if df_original is None:
            return None, None, ("Error loading original file for working copy.", 500)

        base_filename = os.path.basename(uploaded_filepath)
        name, ext = os.path.splitext(base_filename)
        working_filename = f"{name}_working.csv"
        working_filepath = os.path.join(app.config['UPLOAD_FOLDER'], working_filename)

        df_original.to_csv(working_filepath, index=False)
        session['working_filepath'] = working_filepath

    df = load_data(working_filepath)
    if df is None:
        session.pop('working_filepath', None)
        return None, None, redirect(url_for('summary'))

    return df, working_filepath, None

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/upload', methods=['GET', 'POST'])
def upload_csv():
    if request.method == 'POST':
        if 'dataset' not in request.files:
            return "No file part", 400
        file = request.files["dataset"]
        if file.filename == '':
            return "No selected file", 400
        if file and is_allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            session['uploaded_filepath'] = filepath
            session.pop('working_filepath', None)
            return redirect(url_for('summary'))
        else:
            return "Invalid file type. Allowed types: " + ", ".join(ALLOWED_EXTENSIONS), 400
    return render_template("upload.html")

@app.route('/summary')
def summary():
    df, _, error_response = get_working_df_and_path()
    if error_response:
        return error_response

    total_rows = len(df)
    total_missing = df.isnull().sum().sum()
    numeric_cols_count = df.select_dtypes(include=['number']).shape[1]
    categorical_cols_count = df.select_dtypes(include=['object', 'category']).shape[1]

    summary_table = df.describe().to_html(classes='table table-striped')
    head_table = df.head().to_html(classes='table table-striped')

    return render_template("summary.html",
                           summary_table=summary_table,
                           head_table=head_table,
                           total_rows=f"{total_rows:,}",
                           total_missing=f"{total_missing:,}",
                           numeric_cols_count=numeric_cols_count,
                           categorical_cols_count=categorical_cols_count)

@app.route('/visualization')
def visualization():
    df, _, error_response = get_working_df_and_path()
    if error_response:
        return error_response

    bar_graph = ""
    correlation_graph = ""
    histogram = ""
    pie_chart = ""
    box_plot_age = ""
    cgpa_histogram = ""

    # Helper function to generate an error image
    def generate_error_image(message):
        plt.figure(figsize=(6, 4))
        plt.text(0.5, 0.5, f"Error: {message}", ha='center', va='center', transform=plt.gca().transAxes, color='red', fontsize=12)
        plt.axis('off') # Hide axes for a cleaner error message
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png")
        buf.seek(0)
        plt.close()
        return base64.b64encode(buf.read()).decode("utf-8")

    # 1. Bar Graph (Branch wise student count)
    try:
        plt.figure(figsize=(6, 4))
        if "branch" in df.columns:
            df["branch"].value_counts().plot(kind="bar")
            plt.title("Branch wise student count")
            plt.xlabel("Branch")
            plt.ylabel("Count")
        else:
            plt.text(0.5, 0.5, "Column 'branch' not found", ha='center', va='center', transform=plt.gca().transAxes)
            plt.axis('off')
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png")
        buf.seek(0)
        bar_graph = base64.b64encode(buf.read()).decode("utf-8")
    except Exception as e:
        bar_graph = generate_error_image(f"Bar Graph: {e}")
    finally:
        plt.close()

    # 2. Correlation Matrix
    try:
        numeric_df = df.select_dtypes(include=['number'])
        if not numeric_df.empty and len(numeric_df.columns) > 1:
            plt.figure(figsize=(8, 6))
            sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
            plt.title("Correlation Matrix")
        else:
            plt.figure(figsize=(6, 4))
            plt.text(0.5, 0.5, "Not enough numeric columns for correlation matrix", ha='center', va='center', transform=plt.gca().transAxes)
            plt.axis('off')
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png")
        buf.seek(0)
        correlation_graph = base64.b64encode(buf.read()).decode("utf-8")
    except Exception as e:
        correlation_graph = generate_error_image(f"Correlation Matrix: {e}")
    finally:
        plt.close()

    # 3. Histogram (Age distribution)
    try:
        if "age" in df.columns and pd.api.types.is_numeric_dtype(df["age"]):
            plt.figure(figsize=(6, 4))
            plt.hist(df["age"].dropna(), bins=10, edgecolor="black")
            plt.title("Age Distribution of Students")
            plt.xlabel("Age")
            plt.ylabel("Frequency")
        else:
            plt.figure(figsize=(6, 4))
            plt.text(0.5, 0.5, "Column 'age' not found or not numeric", ha='center', va='center', transform=plt.gca().transAxes)
            plt.axis('off')
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png")
        buf.seek(0)
        histogram = base64.b64encode(buf.read()).decode("utf-8")
    except Exception as e:
        histogram = generate_error_image(f"Age Histogram: {e}")
    finally:
        plt.close()

    # 4. Pie Chart (Branch distribution)
    try:
        if "branch" in df.columns:
            plt.figure(figsize=(6, 6))
            df["branch"].value_counts().plot(kind="pie", autopct='%1.1f%%', startangle=90)
            plt.title("Branch Distribution of Students")
            plt.ylabel("") # Hide y-label for pie chart
        else:
            plt.figure(figsize=(6, 4))
            plt.text(0.5, 0.5, "Column 'branch' not found", ha='center', va='center', transform=plt.gca().transAxes)
            plt.axis('off')
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png")
        buf.seek(0)
        pie_chart = base64.b64encode(buf.read()).decode("utf-8")
    except Exception as e:
        pie_chart = generate_error_image(f"Branch Pie Chart: {e}")
    finally:
        plt.close()

    # 5. Box Plot of Age
    try:
        if "age" in df.columns and pd.api.types.is_numeric_dtype(df["age"]):
            plt.figure(figsize=(6, 4))
            plt.boxplot(df["age"].dropna())
            plt.title("Box Plot of Age")
            plt.ylabel("Age")
        else:
            plt.figure(figsize=(6, 4))
            plt.text(0.5, 0.5, "Column 'age' not found or not numeric", ha='center', va='center', transform=plt.gca().transAxes)
            plt.axis('off')
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png")
        buf.seek(0)
        box_plot_age = base64.b64encode(buf.read()).decode("utf-8")
    except Exception as e:
        box_plot_age = generate_error_image(f"Age Box Plot: {e}")
    finally:
        plt.close()

    # 6. CGPA Distribution (Assuming 'cgpa' column exists and is numeric)
    try:
        if "cgpa" in df.columns and pd.api.types.is_numeric_dtype(df["cgpa"]):
            plt.figure(figsize=(6, 4))
            plt.hist(df["cgpa"].dropna(), bins=10, edgecolor="black")
            plt.title("CGPA Distribution")
            plt.xlabel("CGPA")
            plt.ylabel("Frequency")
        else:
            plt.figure(figsize=(6, 4))
            plt.text(0.5, 0.5, "Column 'cgpa' not found or not numeric", ha='center', va='center', transform=plt.gca().transAxes)
            plt.axis('off')
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png")
        buf.seek(0)
        cgpa_histogram = base64.b64encode(buf.read()).decode("utf-8")
    except Exception as e:
        cgpa_histogram = generate_error_image(f"CGPA Histogram: {e}")
    finally:
        plt.close()

    return render_template("visualization.html",
                           bar_graph=bar_graph,
                           correlation_graph=correlation_graph,
                           histogram=histogram,
                           pie_chart=pie_chart,
                           box_plot_age=box_plot_age,
                           cgpa_histogram=cgpa_histogram)

@app.route('/scaling', methods=['GET', 'POST'])
def scaling():
    df, working_filepath, error_response = get_working_df_and_path()
    if error_response:
        return error_response

    if request.method == 'POST':
        method = request.form.get('method')
        numeric_cols = df.select_dtypes(include=['number']).columns
        if df[numeric_cols].isnull().values.any():
            message = "Missing values detected. Handle them first."
            return render_template('scaling.html', message=message)

        df_scaled, message, selected_method, method_description = scale_features(df, method)
        if df_scaled is not None:
            df_scaled.to_csv(working_filepath, index=False)
            tables = df_scaled.head(20).to_html(classes='table table-striped')
            return render_template('scaling.html',
                                   tables=tables,
                                   selected_method=selected_method,
                                   method_description=method_description)
    return render_template('scaling.html')

@app.route('/missing', methods=['GET', 'POST'])
def missing():
    df, working_filepath, error_response = get_working_df_and_path()
    if error_response:
        return error_response

    original_columns = df.columns.tolist()
    missing_counts = df.isnull().sum()
    total_missing = int(missing_counts.sum())
    missing_per_column = missing_counts.to_dict()

    context = {
        "columns": original_columns,
        "selected_column": None,
        "selected_method": None,
        "constant_value": "",
        "status": None,
        "preview": df.head(20).to_html(classes='table table-striped'),
        "updated_filename": os.path.basename(working_filepath),
        "total_missing": total_missing,
        "missing_per_column": missing_per_column
    }

    if request.method == 'POST':
        selected_column = request.form.get('column')
        selected_method = request.form.get('method')
        constant_value = request.form.get('constant_value', '')

        context.update({
            "selected_column": selected_column,
            "selected_method": selected_method,
            "constant_value": constant_value,
        })

        if not selected_column or not selected_method:
            context["status"] = "Please select both a column and a method."
            return render_template('missing.html', **context)

        try:
            df_updated, status = handle_missing_values(df, selected_column, selected_method, constant_value)
            context['status'] = status

            if "Error:" in status:
                # On error, do nothing to the preview, it already shows the 'before' state
                pass
            else:
                # On success, save the file and update the context
                df_updated.to_csv(working_filepath, index=False)
                context['preview'] = df_updated.head(20).to_html(classes='table table-striped')
                
                # Recalculate missing counts for the new dataframe state
                new_missing_counts = df_updated.isnull().sum()
                context['total_missing'] = int(new_missing_counts.sum())
                context['missing_per_column'] = new_missing_counts.to_dict()

                # If a column was dropped, update the list of columns for the dropdown
                if selected_method == 'drop_column':
                    context['columns'] = df_updated.columns.tolist()

        except Exception as e:
            context["status"] = f"An error occurred: {e}"

        return render_template('missing.html', **context)

    return render_template('missing.html', **context)

@app.route('/encoding', methods=['GET', 'POST'])
def encoding():
    df, working_filepath, error_response = get_working_df_and_path()
    if error_response:
        return error_response

    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    context = {
        "columns": categorical_cols,
        "selected_column": None,
        "selected_method": None,
        "status": None,
        "preview": df.head(20).to_html(classes='table table-striped'),
        "updated_filename": os.path.basename(working_filepath)
    }

    if request.method == 'POST':
        selected_column = request.form.get('column')
        selected_method = request.form.get('method')
        
        context.update({
            "selected_column": selected_column,
            "selected_method": selected_method,
        })

        if not selected_column or not selected_method:
            context["status"] = "Please select both a column and a method."
            return render_template('encoding.html', **context)

        try:
            df_updated, status, _ = encode_features(df, selected_column, selected_method)
            context['status'] = status

            if "Error:" not in status:
                df_updated.to_csv(working_filepath, index=False)
                context['preview'] = df_updated.head(20).to_html(classes='table table-striped')
                context['columns'] = df_updated.select_dtypes(include=['object', 'category']).columns.tolist()
            
        except Exception as e:
            context["status"] = f"An error occurred: {e}"

        return render_template('encoding.html', **context)

    return render_template('encoding.html', **context)

@app.route('/logistic-regression', methods=['GET', 'POST'])
@app.route('/lrmodel', methods=['GET', 'POST'])
@app.route('/logisticregression', methods=['GET', 'POST'])
def logistic_regression():
    df, _, error_response = get_working_df_and_path()
    if error_response:
        return error_response

    context = {"result": None, "error": None, "new_cgpa": "8.5"}
    try:
        new_cgpa = request.form.get('new_cgpa', '8.5') if request.method == 'POST' else None
        context["result"] = run_logistic_regression(df, new_cgpa)
        if new_cgpa is not None:
            context["new_cgpa"] = new_cgpa
    except (TypeError, ValueError) as error:
        context["error"] = f"Enter a valid numeric CGPA. {error}"

    return render_template('logisticregression.html', **context)

@app.route('/linear-regression', methods=['GET', 'POST'])
def linear_regression_model():
    df, _, error_response = get_working_df_and_path()
    if error_response:
        return error_response

    context = {
        'mae': None,
        'mse': None,
        'rmse': None,
        'r2': None,
        'm_values': {},
        'c_value': None,
        'predictions': None,
        'message': None,
        'message_type': 'info',
    }

    if request.method == 'POST':
        required_columns = {'cgpa', 'salary_package_lpa'}
        if not required_columns.issubset(df.columns):
            context['message'] = "The dataset must contain 'cgpa' and 'salary_package_lpa' columns."
            context['message_type'] = 'error'
        else:
            model_data = df[['cgpa', 'salary_package_lpa']].copy()
            model_data = model_data.apply(pd.to_numeric, errors='coerce').dropna()
            if len(model_data) < 2:
                context['message'] = 'Not enough numeric data to train the linear regression model.'
                context['message_type'] = 'error'
            else:
                metrics = linear_regression(
                    model_data[['cgpa']], model_data['salary_package_lpa']
                )
                (context['mae'], context['mse'], context['rmse'], context['r2'],
                 context['m_values'], context['c_value'], context['predictions']) = metrics

    return render_template('lrmodel.html', **context)

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
