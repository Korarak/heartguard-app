import streamlit as st
import pandas as pd
import plotly.express as px

# --- 1. CONFIGURATION & SETUP ---
st.set_page_config(
    page_title="HeartGuard Analytics",
    page_icon="❤️",
    layout="wide"
)

# --- 2. OPTIMIZED DATA LOADING ---
@st.cache_data
def load_data():
    """
    Loads and cleans data. Cached to ensure high performance (Real-time).
    Cleaning Logic:
    - Drop duplicates
    - Filter physiological outliers (BMI 10-80, Sleep 1-24)
    """
    df = pd.read_csv(r'd:\ai-skill\5_heart_2020.csv')
    
    # Cleaning (Level 3 Standard)
    df = df.drop_duplicates()
    df = df[(df['BMI'] >= 10) & (df['BMI'] <= 80)]
    df = df[(df['SleepTime'] >= 1) & (df['SleepTime'] <= 24)]
    
    # Pre-calculate convenient binary columns for charts
    df['Target'] = (df['HeartDisease'] == 'Yes').astype(int)
    
    return df

# Initialize Data
with st.spinner('Loading HeartGuard Data...'):
    df_raw = load_data()

# --- 3. SIDEBAR FILTERS (Real-time) ---
st.sidebar.header("Filter Panel")

# 3.1 Demographics
age_options = sorted(df_raw['AgeCategory'].unique())
selected_age = st.sidebar.multiselect("Age Category", age_options, default=age_options)

gender_options = df_raw['Sex'].unique()
selected_gender = st.sidebar.multiselect("Sex", gender_options, default=gender_options)

# 3.2 Risk Factors
st.sidebar.markdown("---")
st.sidebar.subheader("Risk Groups")
smoke_filter = st.sidebar.radio("Smoking Status", ["All", "Smoker", "Non-Smoker"])
mobility_filter = st.sidebar.radio("Difficulty Walking", ["All", "Yes", "No"])

# --- FILTERING LOGIC ---
df_filtered = df_raw.copy()

# Apply Demographics
if selected_age:
    df_filtered = df_filtered[df_filtered['AgeCategory'].isin(selected_age)]
if selected_gender:
    df_filtered = df_filtered[df_filtered['Sex'].isin(selected_gender)]

# Apply Risk Factors
if smoke_filter == "Smoker":
    df_filtered = df_filtered[df_filtered['Smoking'] == 'Yes']
elif smoke_filter == "Non-Smoker":
    df_filtered = df_filtered[df_filtered['Smoking'] == 'No']

if mobility_filter == "Yes":
    df_filtered = df_filtered[df_filtered['DiffWalking'] == 'Yes']
elif mobility_filter == "No":
    df_filtered = df_filtered[df_filtered['DiffWalking'] == 'No']

# --- 4. MAIN LAYOUT (Overview -> Detail) ---

# HEADER
st.title("❤️ HeartGuard Executive Dashboard")
st.markdown("### **Real-time Risk Analysis & Patient Triage**")
st.markdown("---")

# SECTION A: EXECUTIVE OVERVIEW (KPIs)
kpi1, kpi2, kpi3 = st.columns(3)

total_patients = len(df_filtered)
hd_count = df_filtered['Target'].sum()
hd_rate = (hd_count / total_patients * 100) if total_patients > 0 else 0

# Calculate Delta (Comparison to Overall Average)
overall_rate = (df_raw['Target'].sum() / len(df_raw) * 100)
delta_rate = hd_rate - overall_rate

with kpi1:
    st.metric("Total Patients (Filtered)", f"{total_patients:,}")

with kpi2:
    st.metric("Heart Disease Rate", f"{hd_rate:.1f}%", f"{delta_rate:.1f}% vs Avg")

with kpi3:
    st.metric("High Risk Population", f"{hd_count:,}", "Immediate Action Req.")


# SECTION B: VISUALIZATION (Drill Down)
st.markdown("### 📊 Risk Analysis Indicators")

tab1, tab2 = st.tabs(["Age Trend", "Risk Factors"])

with tab1:
    # Chart 1: Age Trend (Line Chart)
    # Group by AgeCategory, calculate Mean HeartDisease
    age_trend = df_filtered.groupby('AgeCategory')['Target'].mean() * 100
    age_trend = age_trend.reset_index(name='RiskPercentage')
    
    fig_line = px.line(
        age_trend, 
        x='AgeCategory', 
        y='RiskPercentage', 
        markers=True,
        title='Heart Disease Probability by Age Group',
        labels={'RiskPercentage': 'Risk Probability (%)', 'AgeCategory': 'Age Band'},
        color_discrete_sequence=['#FF4B4B']
    )
    fig_line.update_layout(yaxis_range=[0, 30])
    st.plotly_chart(fig_line, use_container_width=True)

with tab2:
    col1, col2 = st.columns(2)
    
    with col1:
        # Chart 2: BMI Distribution
        fig_hist = px.histogram(
            df_filtered, 
            x="BMI", 
            color="HeartDisease", 
            nbins=30, 
            title="BMI Distribution by Disease Status",
            color_discrete_map={'Yes': '#FF4B4B', 'No': '#1f77b4'},
            barmode='overlay',
            opacity=0.7
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        
    with col2:
        # Chart 3: Comorbidity Impact
        # Simple aggregation for chart
        risk_metrics = {
            'Stroke Survivors': df_filtered[df_filtered['Stroke']=='Yes']['Target'].mean() * 100,
            'Kidney Disease': df_filtered[df_filtered['KidneyDisease']=='Yes']['Target'].mean() * 100,
            'Diabetics': df_filtered[df_filtered['Diabetic'].str.contains('Yes', na=False)]['Target'].mean() * 100
        }
        df_risk = pd.DataFrame(list(risk_metrics.items()), columns=['Condition', 'RiskRate'])
        
        fig_bar = px.bar(
            df_risk, 
            x='RiskRate', 
            y='Condition', 
            orientation='h',
            title="Comorbidity Impact (Chance of HD)",
            color='RiskRate',
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# SECTION C: DETAIL (Operational List)
st.markdown("---")
st.markdown("### 📋 Patient Detail List (Operational Export)")

with st.expander("View Patient Data Table", expanded=True):
    # Show top 1000 for performance in table view
    st.dataframe(df_filtered.head(1000))
    st.caption(f"Showing first 1,000 of {total_patients} records.")
    
    # Export Button
    csv = df_filtered.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Filtered Data as CSV",
        data=csv,
        file_name='heart_guard_filtered_data.csv',
        mime='text/csv',
    )

# Footer
st.markdown("---")
st.markdown("*Dashboard created by Level 3 Data Analyst Team | Powered by Streamlit*")
