import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import numpy as np
import time

# Load the trained model (with error handling)
try:
    model = joblib.load('recyclability_model.pkl')
except:
    # Create a mock model for demonstration
    class MockModel:
        def predict(self, X):
            # Simple logic based on material type and weight
            material = X['Material_Type'].iloc[0]
            weight = X['Weight'].iloc[0]
            # Aluminum and glass are more likely recyclable
            if material in [0, 1]:  # Aluminum or Glass
                return [1]
            elif material == 2 and weight < 200:  # Paper, light weight
                return [1]
            else:
                return [0]
        
        def predict_proba(self, X):
            pred = self.predict(X)[0]
            if pred == 1:
                return [[0.2, 0.8]]  # 80% confidence recyclable
            else:
                return [[0.75, 0.25]]  # 75% confidence not recyclable
    
    model = MockModel()

# Page configuration
st.set_page_config(
    page_title="EcoPredict AI ♻",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Header
header_container = st.container()
with header_container:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("# 🌱 EcoPredict AI")
        st.markdown("### AI-Powered Recyclability Intelligence Platform")
        st.markdown("---")

# Main layout - three columns as shown in image
main_col1, main_col2, main_col3 = st.columns([1, 2, 1])

# Left Column - Product Analysis
with main_col1:
    st.markdown("## 🔍 Product Analysis")
    
    # Material Type dropdown
    material_options = {
        0: "🥤 Aluminum - Highly Recyclable",
        1: "🍾 Glass - Infinitely Recyclable", 
        2: "📄 Paper - Biodegradable",
        3: "📦 Polystyrene - Limited Recycling",
        4: "🧴 Plastic - Various Types"
    }
    
    material = st.selectbox(
        "*Material Type*",
        options=list(material_options.keys()),
        format_func=lambda x: material_options[x],
        help="Select the primary material of your product"
    )

    # Weight slider
    st.markdown("*Weight Analysis*")
    weight = st.slider(
        "Weight (grams)", 
        min_value=1.0, 
        max_value=1000.0, 
        value=100.0,
        step=1.0,
        help="Heavier items may have different recycling considerations"
    )
    
    # Weight category indicator
    if weight < 50:
        st.success("✅ Light item - Easy to process")
    elif weight < 200:
        st.info("ℹ Medium weight - Standard processing")
    else:
        st.warning("⚠ Heavy item - Special handling may be needed")

    # Packaging Type dropdown
    packaging_options = {
        0: "📋 Flexible - Bags, Films",
        1: "📦 Rigid - Containers, Boxes"
    }
    
    packaging = st.selectbox(
        "*Packaging Type*",
        options=list(packaging_options.keys()),
        format_func=lambda x: packaging_options[x],
        help="Rigid packaging is typically easier to recycle"
    )

    # Plastic Type dropdown
    plastic_options = {
        0: "♻ LDPE - Low-density polyethylene",
        1: "❌ None - No plastic content",
        2: "🔄 PET - Polyethylene terephthalate", 
        3: "⚡ PS - Polystyrene"
    }
    
    plastic_type = st.selectbox(
        "*Plastic Type*",
        options=list(plastic_options.keys()),
        format_func=lambda x: plastic_options[x],
        help="Different plastic types have varying recyclability"
    )

# Middle Column - Prediction Dashboard
with main_col2:
    st.markdown("## 📊 Prediction Dashboard")
    
    # Analyze button
    predict_button = st.button(
        "🔮 *ANALYZE RECYCLABILITY*", 
        type="primary",
        use_container_width=True
    )
    
    if predict_button:
        # Progress bar animation
        progress_container = st.container()
        with progress_container:
            progress_bar = st.progress(0, text="🔍 Starting analysis...")
            
            analysis_steps = [
                (25, "🔬 Analyzing material composition..."),
                (50, "⚖ Evaluating weight factors..."),
                (75, "🤖 Running AI model..."),
                (100, "✨ Generating results...")
            ]
            
            for progress, text in analysis_steps:
                progress_bar.progress(progress, text=text)
                time.sleep(0.3)
            
            progress_bar.empty()
        
        # Make prediction
        input_df = pd.DataFrame({
            'Material_Type': [material],
            'Weight': [weight],
            'Packaging_Type': [packaging],
            'Plastic_Type': [plastic_type]
        })

        prediction = model.predict(input_df)[0]
        prediction_proba = model.predict_proba(input_df)[0]
        
        # Show result
        if prediction == 1:
            st.balloons()
            st.success("# ✅ RECYCLABLE!")
            st.markdown("### 🎉 This product can be recycled!")
            confidence = prediction_proba[1] * 100
        else:
            st.error("# ❌ NOT RECYCLABLE")
            st.markdown("### 🚫 This product has limited recycling options")
            confidence = prediction_proba[0] * 100

        # Environmental Impact Score Gauge
        gauge_fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = confidence,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "🌍 Environmental Impact Score", 'font': {'size': 18}},
            gauge = {
                'axis': {'range': [None, 100], 'tickwidth': 1},
                'bar': {'color': "#1f77b4" if prediction == 1 else "#d62728"},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 40], 'color': '#ffcccb'},
                    {'range': [40, 60], 'color': '#fff2cc'},
                    {'range': [60, 80], 'color': '#d4edda'},
                    {'range': [80, 100], 'color': '#c8e6c9'}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        gauge_fig.update_layout(
            height=350,
            font={'color': "darkblue", 'family': "Arial"},
            paper_bgcolor="rgba(255,255,255,0.8)",
            margin=dict(l=20, r=20, t=80, b=20)
        )
        
        st.plotly_chart(gauge_fig, use_container_width=True)

# Right Column - Live Statistics
with main_col3:
    st.markdown("## 📈 Live Statistics")
    
    # Generate random statistics for demo
    daily_recycled = np.random.randint(20000, 25000)
    weekly_saved = np.random.randint(400, 500)
    monthly_impact = np.random.randint(2000, 2500)
    
    st.metric(
        label="🌍 Items Recycled Today",
        value=f"{daily_recycled:,}",
        delta=f"+{np.random.randint(200, 300)}"
    )
    
    st.metric(
        label="💚 CO₂ Saved This Week", 
        value=f"{weekly_saved} kg",
        delta=f"+{np.random.randint(25, 35)} kg"
    )
    
    st.metric(
        label="⚡ Energy Saved This Month",
        value=f"{monthly_impact} kWh", 
        delta=f"+{np.random.randint(150, 200)} kWh"
    )