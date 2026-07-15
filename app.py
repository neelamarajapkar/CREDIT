import streamlit as st
import pandas as pd
import joblib
import os


@st.cache_data
def load_metrics():
    path = 'models/metrics.json'
    if not os.path.exists(path):
        return {}
    try:
        import json
        with open(path, 'r') as f:
            return json.load(f)
    except Exception:
        # Fallback: try joblib load if file was saved with joblib
        try:
            return joblib.load(path)
        except Exception:
            return {}


@st.cache_data
def load_models():
    models = {}
    if os.path.exists('models'):
        for fname in os.listdir('models'):
            if fname.endswith('.joblib') and fname != 'preprocessor.joblib':
                key = fname.replace('.joblib', '')
                models[key] = joblib.load(os.path.join('models', fname))
    return models


@st.cache_data
def load_preprocessor():
    path = 'models/preprocessor.joblib'
    return joblib.load(path) if os.path.exists(path) else None


def main():
    st.title('Credit Approval Prediction')
    st.write('Select a model and enter applicant details to predict approval (1 = approved).')

    df = pd.read_csv('credit.csv')
    models = load_models()
    metrics = load_metrics()
    preproc_info = load_preprocessor()

    if not models:
        st.warning('No trained models found. Run `python train_model.py` first to train models.')
        return

    model_name = st.sidebar.selectbox('Model', list(models.keys()))

    st.sidebar.markdown('**Model accuracies**')
    for k, v in metrics.items():
        st.sidebar.write(f'{k}: {v:.3f}')

    # Build input form
    with st.form('input_form'):
        st.subheader('Applicant information')
        # Categorical fields
        gender = st.selectbox('Gender', sorted(df['Gender'].dropna().unique().tolist()))
        education = st.selectbox('Education', sorted(df['Education'].dropna().unique().tolist()))
        marital = st.selectbox('Marital Status', sorted(df['Marital Status'].dropna().unique().tolist()))
        home_status = st.selectbox('Home Status', sorted(df['Home Status'].dropna().unique().tolist()))
        employment = st.selectbox('Employment Type', sorted(df['Employment Type'].dropna().unique().tolist()))
        region = st.selectbox('Region', sorted(df['Region'].dropna().unique().tolist()))
        industry = st.selectbox('Industry', sorted(df['Industry'].dropna().unique().tolist()))
        has_mortgage = st.selectbox('Has Mortgage', sorted(df['Has Mortgage'].dropna().unique().tolist()))
        prior_default = st.selectbox('Prior Default', sorted(df['Prior Default'].dropna().unique().tolist()))

        # Numeric fields
        age = st.number_input('Age', min_value=18, max_value=100, value=30)
        income = st.number_input('Annual Income($)', value=50000.0)
        emp_years = st.number_input('Employment Years', min_value=0.0, value=1.0)
        months_address = st.number_input('Months At Address', min_value=0.0, value=24.0)
        credit_score = st.number_input('Credit Score', min_value=300.0, max_value=900.0, value=650.0)
        num_cards = st.number_input('Num Credit Cards', min_value=0, value=1)
        cred_util = st.number_input('Credit Utilization(%)', min_value=0.0, max_value=100.0, value=30.0)
        late_pay = st.number_input('Num Late Payments', min_value=0, value=0)
        inquiries = st.number_input('Num Inquiries 6M', min_value=0, value=0)
        monthly_debt = st.number_input('Monthly Debt($)', min_value=0.0, value=1000.0)
        savings = st.number_input('Savings Balance($)', min_value=0.0, value=1000.0)

        submitted = st.form_submit_button('Predict')

    if submitted:
        input_df = pd.DataFrame([{
            'Gender': gender,
            'Education': education,
            'Marital Status': marital,
            'Home Status': home_status,
            'Employment Type': employment,
            'Region': region,
            'Industry': industry,
            'Has Mortgage': has_mortgage,
            'Prior Default': prior_default,
            'Age': age,
            'Annual Income($)': income,
            'Employment Years': emp_years,
            'Months At Address': months_address,
            'Credit Score': credit_score,
            'Num Credit Cards': num_cards,
            'Credit Utilization(%)': cred_util,
            'Num Late Payments': late_pay,
            'Num Inquiries 6M': inquiries,
            'Monthly Debt($)': monthly_debt,
            'Savings Balance($)': savings,
        }])

        pipe = models[model_name]
        pred = pipe.predict(input_df)[0]

        st.write('**Prediction Result**')

        # If model supports predict_proba, show probability breakdown for both classes
        if hasattr(pipe, 'predict_proba'):
            probs = pipe.predict_proba(input_df)[0]
            classes = list(pipe.classes_)
            # find probability for approved (1) and not approved (0)
            try:
                approved_idx = classes.index(1)
            except ValueError:
                approved_idx = None
            try:
                notapproved_idx = classes.index(0)
            except ValueError:
                notapproved_idx = None

            approved_prob = float(probs[approved_idx]) if approved_idx is not None else 0.0
            notapproved_prob = float(probs[notapproved_idx]) if notapproved_idx is not None else 0.0

            # Display banner (green for approved, red for not approved)
            if int(pred) == 1:
                st.success('Approved')
            else:
                st.error('Not Approved')

            st.markdown('**Probability details:**')
            st.write(f'- Not Approved: {notapproved_prob*100:.2f}%')
            st.write(f'- Approved: {approved_prob*100:.2f}%')

            # Progress bars for visual clarity
            st.progress(int(approved_prob * 100))

        else:
            # Fallback when predict_proba not available
            st.write('Approved' if int(pred) == 1 else 'Not approved')


if __name__ == '__main__':
    main()
