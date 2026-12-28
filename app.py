
import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load model and preprocessing objects
with open('/content/best_knn_model (4).pkl', 'rb') as file:
    bundle = pickle.load(file)

model = bundle['model']
imputer = bundle['imputer']
scaler = bundle['scaler']
pca = bundle['pca']
feature_columns = bundle['feature_columns']
num_indices = bundle['num_indices']

st.title("Flipkart Customer Satisfaction Prediction")
st.write("Predict customer satisfaction using Machine Learning.")

# User inputs
channel = st.selectbox("Channel", ["Email", "Inbound", "Outcall"])

category = st.selectbox("Category", [
    "App/website", "Cancellation", "Feedback",
    "Offers & Cashback", "Onboarding related",
    "Order Related", "Others", "Payments related",
    "Product Queries", "Refund Related", "Returns",
    "Shopzilla Related"
])

subcategory = st.selectbox("Sub-category", [
    "Account updation", "Affiliate Offers",
    "App/website Related", "Billing Related",
    "COD Refund Details", "Call back request",
    "Call disconnected", "Card/EMI",
    "Commission related", "Customer Requested Modifications",
    "Damaged", "Delayed", "Exchange / Replacement",
    "Fraudulent User", "General Enquiry", "Installation/demo",
    "Instant discount", "Invoice request",
    "Issues with Shopzilla App", "Life Insurance",
    "Missing", "Non Order related", "Not Needed",
    "Online Payment Issues", "Order Verification",
    "Order status enquiry", "Other Account Related Issues",
    "Other Cashback", "Others", "PayLater related",
    "Payment pending", "Payment related Queries",
    "Policy Related", "Priority delivery",
    "Product Specific Information", "Product related Issues",
    "Refund Enquiry", "Refund Related Issues",
    "Return cancellation", "Return request",
    "Reverse Pickup Enquiry", "Self-Help",
    "Seller Cancelled Order", "Seller onboarding",
    "Service Center - Service Denial", "Service Centres Related",
    "Shopzila Premium Related", "Shopzilla Rewards",
    "Signup Issues", "Technician Visit",
    "UnProfessional Behaviour", "Unable to Login",
    "Unable to track", "Wallet related",
    "Warranty related", "Wrong", "e-Gift Voucher"
])

product = st.selectbox("Product Category", [
    "Affiliates", "Books & General merchandise",
    "Electronics", "Furniture", "GiftCard", "Home",
    "Home Appliences", "LifeStyle", "Mobile"
])

tenure = st.selectbox("Tenure Bucket", [
    "0-30", "31-60", "61-90", ">90", "On Job Training"
])

shift = st.selectbox("Agent Shift", [
    "Afternoon", "Evening", "Morning", "Night", "Split"
])

issue_date = st.date_input("Issue Date")
issue_time = st.time_input("Issue Time")

response_time = st.number_input(
    "Response Time (Minutes)", min_value=0.0, value=10.0
)

if st.button("Predict CSAT Score"):

    # Create input with all 90 features
    input_data = pd.DataFrame(
        np.zeros((1, len(feature_columns))),
        columns=feature_columns
    )

    # Set one-hot encoded values
    categories = {
        "channel_name": channel,
        "category": category,
        "Sub-category": subcategory,
        "Product_category": product,
        "Tenure Bucket": tenure,
        "Agent Shift": shift
    }

    for prefix, value in categories.items():
        column_name = prefix + "_" + value

        if column_name in input_data.columns:
            input_data[column_name] = 1

    # Set numerical features
    input_data["Response_Time"] = response_time
    input_data["Issue_Hour"] = issue_time.hour
    input_data["Issue_Day"] = issue_date.weekday()
    input_data["Issue_Month"] = issue_date.month

    # Apply preprocessing
    processed_data = imputer.transform(input_data)

    processed_data[:, num_indices] = scaler.transform(
        processed_data[:, num_indices]
    )

    processed_data = pca.transform(processed_data)

    # Prediction
    prediction = model.predict(processed_data)[0]

    st.success(f"Predicted CSAT Score: {prediction} / 5")
