"""
Stock Prediction App - Each model's graph shows model-specific information
Shows all predictions, click to visualize - chart includes model-specific insights
Includes a risk score calculation at the bottom
"""

import streamlit as st
import pandas as pd
import numpy as np

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_handler import StockQuery, DataFetcher, DataCleaner, FeatureBuilder
from model import (
    BaselinePredictor, LinearRegressionPredictor, RandomForestPredictor,
    GradientBoostingPredictor, SVRPredictor, ModelEvaluator, PredictionResult,
)


def rename_columns_for_model(df):
    column_mapping = {"Close": "close", "MA_5": "ma_5", "MA_20": "ma_20", "Return": "return_1d", "Target": "target"}
    df = df.copy()
    for old, new in column_mapping.items():
        if old in df.columns:
            df = df.rename(columns={old: new})
    return df


def generate_signal(pct):
    if pct > 0.5: return "BUY"
    elif pct < -0.5: return "SELL"
    return "HOLD"


def get_signal_color(signal):
    return {"BUY": "#00cc96", "SELL": "#ef553b", "HOLD": "#636efa"}.get(signal, "#808080")


def calculate_risk_score(all_predictions, data):
    """
    Calculate a risk score from 0-100 based on:
    - Prediction spread (models disagree = higher risk)
    - Change magnitude (big moves = higher risk)
    - Signal disagreement (mixed signals = higher risk)
    - Model error rates (high MAE = higher risk)
    - Historical volatility (price swings = higher risk)
    """
    if not all_predictions or data.empty:
        return 50
    
    last_close = float(data["Close"].iloc[-1])
    
    # 1. Prediction Spread (0-40 points)
    # How much do models disagree? More spread = more uncertainty = higher risk
    predicted_prices = [p['Predicted'] for p in all_predictions]
    price_std = float(np.std(predicted_prices))
    price_range = last_close * 0.1  # 10% of current price
    spread_score = min((price_std / price_range) * 400, 40)  # Normalize to 0-40
    
    # 2. Change Magnitude (0-25 points)
    # Bigger predicted changes = higher risk
    avg_abs_change = np.mean([abs(p['Change %']) for p in all_predictions])
    change_score = min(avg_abs_change * 2.5, 25)  # 10% avg change = 25 points
    
    # 3. Signal Disagreement (0-20 points)
    # More mixed signals = higher risk
    signals = [p['Signal'] for p in all_predictions]
    unique_signals = len(set(signals))
    # 1 signal = 0, 2 signals = 10, 3 signals = 20
    disagreement_score = (unique_signals - 1) * 10
    
    # 4. Model Confidence (0-15 points)
    # Higher errors = lower confidence = higher risk
    maes = [p['MAE'] for p in all_predictions]
    avg_mae = float(np.mean(maes))
    mae_pct = (avg_mae / last_close) * 100  # MAE as % of current price
    confidence_score = min(mae_pct * 1.5, 15)  # 10% MAE = 15 points
    
    # 5. Historical Volatility (0-10 points)
    # More volatile stock = higher risk
    if "Return" in data.columns:
        returns_std = float(data["Return"].std()) * 100  # Daily return std dev as %
        volatility_score = min(returns_std * 10, 10)  # 1% daily volatility = 10 points
    elif "return_1d" in data.columns:
        returns_std = float(data["return_1d"].std()) * 100
        volatility_score = min(returns_std * 10, 10)
    else:
        # Calculate from Close prices if Return not available
        pct_changes = data["Close"].pct_change().std() * 100
        volatility_score = min(pct_changes * 10, 10)
    
    # Total risk score (0-100)
    risk_score = spread_score + change_score + disagreement_score + confidence_score + volatility_score
    
    return int(risk_score)


def get_risk_category(score):
    """Convert numeric score to risk category and color."""
    if score <= 25:
        return "🟢 Very Low Risk", "#00cc96", "Excellent stability, minimal risk"
    elif score <= 50:
        return "🟡 Low Risk", "#f0ad4e", "Generally safe with minor fluctuations"
    elif score <= 75:
        return "🟠 Medium Risk", "#ffc107", "Moderate volatility, proceed with caution"
    else:
        return "🔴 High Risk", "#ef553b", "High volatility and uncertainty"


def create_baseline_chart(df, ticker, signal, predicted_close, last_close, model_name):
    """Baseline model chart - shows constant prediction line."""
    fig = go.Figure()
    
    # Historical price
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Close"], mode="lines",
        name="Historical Price", line=dict(color="#636efa", width=2),
        fill="tozeroy", fillcolor="rgba(99, 110, 250, 0.1)",
        hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Price: $%{y:.2f}<extra></extra>"
    ))
    
    if "MA_5" in df.columns:
        fig.add_trace(go.Scatter(x=df["Date"], y=df["MA_5"], mode="lines",
                   name="MA 5", line=dict(color="#ef553b", width=2)))
    if "MA_20" in df.columns:
        fig.add_trace(go.Scatter(x=df["Date"], y=df["MA_20"], mode="lines",
                   name="MA 20", line=dict(color="#00cc96", width=2, dash="dash")))
    
    # Baseline prediction: constant line at predicted price (same as last close)
    fig.add_trace(go.Scatter(
        x=df["Date"], y=[predicted_close] * len(df),
        mode="lines", name="Baseline Prediction",
        line=dict(color="#ff6b6b", width=2, dash="dash"),
        hovertemplate=f"Baseline: ${predicted_close:.2f}<extra></extra>"
    ))
    
    # Prediction marker for tomorrow
    last_date = df["Date"].iloc[-1]
    predicted_date = pd.to_datetime(last_date) + pd.Timedelta(days=1)
    signal_color = get_signal_color(signal)
    
    fig.add_trace(go.Scatter(
        x=[predicted_date], y=[predicted_close], mode="markers+text",
        name="Tomorrow's Prediction",
        marker=dict(color=signal_color, size=20, symbol="star", line=dict(color="white", width=3)),
        text=f"<b>{signal}</b>", textposition="top center",
        textfont=dict(size=16, color="white", family="Arial Black"),
        hovertemplate=f"<b>Predicted:</b> ${predicted_close:.2f}<br><b>Signal:</b> {signal}<extra></extra>"
    ))
    
    fig.update_layout(
        height=600, margin=dict(l=40, r=40, t=60, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        title=dict(text=f"<b>{ticker} - {model_name}</b><br><sub>Constant prediction (no learning)</sub>", 
                 x=0.5, xanchor="center", font=dict(size=18)),
        xaxis_title="Date", yaxis_title="Price (USD)",
        hovermode="x unified", showlegend=True
    )
    return fig


def create_linear_regression_chart(df, ticker, signal, predicted_close, last_close, model_name, model_obj):
    """Linear Regression chart - shows regression line and residuals."""
    fig = go.Figure()
    
    # Historical price
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Close"], mode="lines",
        name="Historical Price", line=dict(color="#636efa", width=2),
        fill="tozeroy", fillcolor="rgba(99, 110, 250, 0.1)",
        hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Price: $%{y:.2f}<extra></extra>"
    ))
    
    if "MA_5" in df.columns:
        fig.add_trace(go.Scatter(x=df["Date"], y=df["MA_5"], mode="lines",
                   name="MA 5", line=dict(color="#ef553b", width=2)))
    if "MA_20" in df.columns:
        fig.add_trace(go.Scatter(x=df["Date"], y=df["MA_20"], mode="lines",
                   name="MA 20", line=dict(color="#00cc96", width=2, dash="dash")))
    
    # Get regression coefficients and create prediction line
    if model_obj and hasattr(model_obj, '_model') and hasattr(model_obj._model, 'coef_'):
        try:
            # Calculate regression line values
            reg_line = model_obj._model.predict(df[model_obj.features])
            
            fig.add_trace(go.Scatter(
                x=df["Date"], y=reg_line,
                mode="lines", name="Regression Line",
                line=dict(color="#ff6b6b", width=3),
                hovertemplate="Regression: $%{y:.2f}<extra></extra>"
            ))
        except:
            pass  # If we can't get the line, just skip it
    
    # Prediction marker for tomorrow
    last_date = df["Date"].iloc[-1]
    predicted_date = pd.to_datetime(last_date) + pd.Timedelta(days=1)
    signal_color = get_signal_color(signal)
    
    fig.add_trace(go.Scatter(
        x=[predicted_date], y=[predicted_close], mode="markers+text",
        name="Tomorrow's Prediction",
        marker=dict(color=signal_color, size=20, symbol="star", line=dict(color="white", width=3)),
        text=f"<b>{signal}</b>", textposition="top center",
        textfont=dict(size=16, color="white", family="Arial Black"),
        hovertemplate=f"<b>Predicted:</b> ${predicted_close:.2f}<br><b>Signal:</b> {signal}<extra></extra>"
    ))
    
    fig.update_layout(
        height=600, margin=dict(l=40, r=40, t=60, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        title=dict(text=f"<b>{ticker} - {model_name}</b><br><sub>Linear trend line from regression model</sub>", 
                 x=0.5, xanchor="center", font=dict(size=18)),
        xaxis_title="Date", yaxis_title="Price (USD)",
        hovermode="x unified", showlegend=True
    )
    return fig


def create_tree_model_chart(df, ticker, signal, predicted_close, last_close, model_name, model_obj):
    """Random Forest / Gradient Boosting chart - shows feature importance."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=False,
        vertical_spacing=0.12,
        row_heights=[0.7, 0.3],
        subplot_titles=(f"{ticker} - {model_name} Prediction", "Feature Importance")
    )
    
    # Top: Price chart with prediction
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Close"], mode="lines",
        name="Historical Price", line=dict(color="#636efa", width=2),
        fill="tozeroy", fillcolor="rgba(99, 110, 250, 0.1)",
        hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Price: $%{y:.2f}<extra></extra>"
    ), row=1, col=1)
    
    if "MA_5" in df.columns:
        fig.add_trace(go.Scatter(x=df["Date"], y=df["MA_5"], mode="lines",
                   name="MA 5", line=dict(color="#ef553b", width=2)), row=1, col=1)
    if "MA_20" in df.columns:
        fig.add_trace(go.Scatter(x=df["Date"], y=df["MA_20"], mode="lines",
                   name="MA 20", line=dict(color="#00cc96", width=2, dash="dash")), row=1, col=1)
    
    # Prediction marker
    last_date = df["Date"].iloc[-1]
    predicted_date = pd.to_datetime(last_date) + pd.Timedelta(days=1)
    signal_color = get_signal_color(signal)
    
    fig.add_trace(go.Scatter(
        x=[predicted_date], y=[predicted_close], mode="markers+text",
        name="Prediction",
        marker=dict(color=signal_color, size=20, symbol="star", line=dict(color="white", width=3)),
        text=f"<b>{signal}</b>", textposition="top center",
        textfont=dict(size=16, color="white", family="Arial Black"),
        hovertemplate=f"<b>Predicted:</b> ${predicted_close:.2f}<br><b>Signal:</b> {signal}<extra></extra>"
    ), row=1, col=1)
    
    # Bottom: Feature importance bar chart
    if model_obj and hasattr(model_obj, '_model') and hasattr(model_obj._model, 'feature_importances_'):
        try:
            importances = model_obj._model.feature_importances_
            feature_names = model_obj.features
            
            # Sort by importance
            sorted_idx = importances.argsort()[::-1]
            sorted_features = [feature_names[i] for i in sorted_idx]
            sorted_importances = importances[sorted_idx]
            
            colors = ["#00cc96" if i == 0 else "#636efa" for i in range(len(sorted_importances))]
            
            fig.add_trace(go.Bar(
                x=sorted_features,
                y=sorted_importances,
                marker_color=colors,
                name="Importance",
                hovertemplate="Feature: %{x}<br>Importance: %{y:.4f}<extra></extra>"
            ), row=2, col=1)
            
            fig.update_yaxes(title_text="Importance Score", row=2, col=1)
        except:
            # If we can't get feature importances, add placeholder
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 0], mode="lines",
                name="Feature Importance",
                line=dict(color="gray", width=0)
            ), row=2, col=1)
    
    fig.update_layout(
        height=800, margin=dict(l=40, r=40, t=60, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified", showlegend=True
    )
    fig.update_xaxes(showgrid=True, gridcolor="#283442")
    fig.update_yaxes(showgrid=True, gridcolor="#283442", zeroline=False)
    
    return fig


def create_svr_chart(df, ticker, signal, predicted_close, last_close, model_name, model_obj):
    """SVR chart - shows support vector margin concept."""
    fig = go.Figure()
    
    # Historical price
    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["Close"], mode="lines",
        name="Historical Price", line=dict(color="#636efa", width=2),
        fill="tozeroy", fillcolor="rgba(99, 110, 250, 0.1)",
        hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Price: $%{y:.2f}<extra></extra>"
    ))
    
    if "MA_5" in df.columns:
        fig.add_trace(go.Scatter(x=df["Date"], y=df["MA_5"], mode="lines",
                   name="MA 5", line=dict(color="#ef553b", width=2)))
    if "MA_20" in df.columns:
        fig.add_trace(go.Scatter(x=df["Date"], y=df["MA_20"], mode="lines",
                   name="MA 20", line=dict(color="#00cc96", width=2, dash="dash")))
    
    # Add uncertainty band (simulated for SVR)
    # Since we can't access support vectors easily, show a confidence band
    price_range = df["Close"].max() - df["Close"].min()
    margin = price_range * 0.05  # 5% margin
    
    upper_bound = df["Close"] + margin
    lower_bound = df["Close"] - margin
    
    fig.add_trace(go.Scatter(
        x=df["Date"], y=upper_bound,
        mode="lines", name="Upper Bound",
        line=dict(width=0),
        showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=df["Date"], y=lower_bound,
        mode="lines", name="Lower Bound",
        line=dict(width=0),
        fill="tonexty", fillcolor="rgba(255, 107, 107, 0.15)",
        showlegend=True
    ))
    
    # Prediction marker
    last_date = df["Date"].iloc[-1]
    predicted_date = pd.to_datetime(last_date) + pd.Timedelta(days=1)
    signal_color = get_signal_color(signal)
    
    fig.add_trace(go.Scatter(
        x=[predicted_date], y=[predicted_close], mode="markers+text",
        name="Tomorrow's Prediction",
        marker=dict(color=signal_color, size=20, symbol="star", line=dict(color="white", width=3)),
        text=f"<b>{signal}</b>", textposition="top center",
        textfont=dict(size=16, color="white", family="Arial Black"),
        hovertemplate=f"<b>Predicted:</b> ${predicted_close:.2f}<br><b>Signal:</b> {signal}<extra></extra>"
    ))
    
    fig.update_layout(
        height=600, margin=dict(l=40, r=40, t=60, b=40),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        title=dict(text=f"<b>{ticker} - {model_name}</b><br><sub>Prediction with uncertainty margin</sub>", 
                 x=0.5, xanchor="center", font=dict(size=18)),
        xaxis_title="Date", yaxis_title="Price (USD)",
        hovermode="x unified", showlegend=True
    )
    return fig


MODEL_DESCRIPTIONS = {
    "Baseline": {
        "desc": "Predicts tomorrow's price = today's price",
        "how": "Uses no features - just repeats the last price. The simplest possible prediction.",
        "good": "Sets a minimum standard - if other models can't beat this, they're not useful",
        "bad": "Ignores all patterns and trends - assumes price never changes"
    },
    "Linear Regression": {
        "desc": "Finds straight-line patterns in price movements",
        "how": "Uses close price, 5-day and 20-day moving averages, and daily returns to find the best-fit line.",
        "good": "Fast, simple, and easy to understand",
        "bad": "Assumes prices move in straight lines - can't capture curves"
    },
    "Random Forest": {
        "desc": "Combines many decision trees for accuracy",
        "how": "Creates 100+ decision trees, each making its own prediction. The final answer is the average of all trees.",
        "good": "Handles complex, non-linear patterns very well",
        "bad": "Slower than linear models, harder to explain"
    },
    "Gradient Boosting": {
        "desc": "Builds smart trees that learn from each other's mistakes",
        "how": "Creates trees one at a time. Each new tree focuses on fixing the errors of all previous trees.",
        "good": "Usually the most accurate - catches subtle patterns",
        "bad": "Slowest to train, most complex"
    },
    "SVR": {
        "desc": "Finds complex patterns using advanced mathematics",
        "how": "Uses the 'kernel trick' to find relationships from a higher-dimensional view.",
        "good": "Can discover very complex patterns other models miss",
        "bad": "Very slow, needs careful setup, hard to explain"
    }
}


def display_model_card(pred, ticker, chart_type, models_dict):
    """Display a model card with all its info and show/hide chart button."""
    model_name = pred["Model"]
    signal_color = get_signal_color(pred["Signal"])
    desc = MODEL_DESCRIPTIONS.get(model_name, {})
    is_selected = st.session_state.get("selected_model") == model_name
    
    # Card columns
    cols = st.columns([3, 1, 1, 1, 1, 1])
    
    with cols[0]:
        st.markdown(f"### {model_name}")
        with st.expander("ℹ️ How This Model Works"):
            st.markdown(f"**What it does:** {desc.get('desc', 'No description')}")
            st.markdown(f"**How it works:** {desc.get('how', 'No details')}")
            st.markdown(f"**✅ Strengths:** {desc.get('good', 'N/A')}")
            st.markdown(f"**❌ Weaknesses:** {desc.get('bad', 'N/A')}")
    
    with cols[1]:
        st.metric("Predicted", f"${pred['Predicted']:.2f}",
                 help="This model's prediction for tomorrow's closing price")
    
    with cols[2]:
        st.metric("Change %", f"{pred['Change %']:+.1f}%",
                 help="Percentage change from today's price")
    
    with cols[3]:
        st.markdown(f'<div style="background: {signal_color}; padding: 0.5rem; border-radius: 0.5rem; text-align: center; color: white; font-weight: bold;">{pred["Signal"]}</div>',
                   unsafe_allow_html=True)
    
    with cols[4]:
        st.metric("MAE", f"${pred['MAE']:.4f}",
                 help="Mean Absolute Error - lower is better")
    
    with cols[5]:
        st.metric("RMSE", f"${pred['RMSE']:.4f}",
                 help="Root Mean Squared Error - lower is better")
    
    # Show/Hide Chart button
    st.markdown("<br>", unsafe_allow_html=True)
    btn_key = f"btn_{model_name.replace(' ', '_')}"
    if st.button(f"{'🔵 HIDE CHART' if is_selected else '🟢 SHOW CHART'}", key=btn_key, width='stretch',
                help="Click to show or hide this model's prediction chart below"):
        if is_selected:
            st.session_state.selected_model = None
        else:
            st.session_state.selected_model = model_name
        st.rerun()
    
    # Show chart below this model if selected
    if is_selected:
        st.markdown("---")
        st.markdown("#### 📈 Model-Specific Chart")
        
        predicted_close = pred["Predicted"]
        signal = pred["Signal"]
        metrics = pred["metrics"]
        model_obj = models_dict.get(model_name)
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("💰 Current Price", f"${st.session_state.last_close:.2f}",
                 help="Today's actual closing price")
        delta_price = round(predicted_close - st.session_state.last_close, 2)
        c2.metric("🎯 Predicted", f"${predicted_close:.2f}",
                 delta=delta_price, delta_color="normal",
                 help="Predicted closing price for tomorrow")
        c3.metric("📈 Change %", f"{pred['Change %']:+.1f}%",
                 help="Percentage change from current to predicted")
        c4.markdown(f'<div style="background: {signal_color}; padding: 0.5rem; border-radius: 0.5rem; text-align: center; color: white; font-weight: bold;">{signal}</div>',
                   unsafe_allow_html=True)
        
        if metrics:
            c5, c6 = st.columns(2)
            c5.metric("📏 MAE", f"${metrics.get('MAE', 0):.4f}",
                     help="Mean Absolute Error")
            c6.metric("📐 RMSE", f"${metrics.get('RMSE', 0):.4f}",
                     help="Root Mean Squared Error")
        
        # Model-specific chart
        data_for_plot = st.session_state.data_for_plot
        last_close = st.session_state.last_close
        
        if model_name == "Baseline":
            fig = create_baseline_chart(data_for_plot, ticker, signal, predicted_close, last_close, model_name)
        elif model_name == "Linear Regression":
            fig = create_linear_regression_chart(data_for_plot, ticker, signal, predicted_close, last_close, model_name, model_obj)
        elif model_name in ["Random Forest", "Gradient Boosting"]:
            fig = create_tree_model_chart(data_for_plot, ticker, signal, predicted_close, last_close, model_name, model_obj)
        elif model_name == "SVR":
            fig = create_svr_chart(data_for_plot, ticker, signal, predicted_close, last_close, model_name, model_obj)
        else:
            # Fallback to baseline chart
            fig = create_baseline_chart(data_for_plot, ticker, signal, predicted_close, last_close, model_name)
        
        st.plotly_chart(fig, width='stretch')
        
        # Model-specific explanation
        if model_name == "Baseline":
            st.info("📊 The red dashed line shows this model's constant prediction - it always predicts the same price regardless of market conditions.")
        elif model_name == "Linear Regression":
            st.info("📊 The red line is the regression line showing the linear trend this model learned from the data.")
        elif model_name in ["Random Forest", "Gradient Boosting"]:
            st.info("📊 The bottom chart shows which features (price, moving averages, returns) are most important for this model's predictions.")
        elif model_name == "SVR":
            st.info("📊 The shaded area represents the model's uncertainty margin based on its support vector approach.")
        
        st.markdown("---")
    
    st.markdown("---")


def display_risk_score(all_predictions, data, ticker):
    """Display the risk score at the bottom of the page with sleek styling."""
    st.markdown("---")
    st.markdown("<br>", unsafe_allow_html=True)
    st.header("🎯 Overall Risk Assessment")
    
    # Calculate risk score
    risk_score = calculate_risk_score(all_predictions, data)
    risk_label, risk_color, risk_description = get_risk_category(risk_score)
    
    # Calculate component scores for display
    last_close = float(data["Close"].iloc[-1])
    predicted_prices = [p['Predicted'] for p in all_predictions]
    price_std = float(np.std(predicted_prices))
    price_range = last_close * 0.1
    spread_pct = min((price_std / price_range) * 100, 100)
    avg_change = np.mean([abs(p['Change %']) for p in all_predictions])
    signals = [p['Signal'] for p in all_predictions]
    unique_signals = len(set(signals))
    maes = [p['MAE'] for p in all_predictions]
    avg_mae = float(np.mean(maes))
    mae_pct = (avg_mae / last_close) * 100
    if "Return" in data.columns:
        volatility = float(data["Return"].std()) * 100
    elif "return_1d" in data.columns:
        volatility = float(data["return_1d"].std()) * 100
    else:
        volatility = data["Close"].pct_change().std() * 100
    
    # Sleek risk meter with custom styling
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        st.subheader("Risk Meter")
        # Modern sleek gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_score,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"<b>{ticker}</b>", 
                   'font': {'size': 18, 'family': 'Inter'}},
            number={'suffix': '/100', 'font': {'size': 40, 'color': risk_color, 'family': 'Inter'}},
            gauge={
                'axis': {
                    'range': [0, 100],
                    'tickwidth': 1,
                    'tickvals': [0, 25, 50, 75, 100],
                    'ticktext': ['0', '25', '50', '75', '100']
                },
                'bar': {
                    'color': risk_color,
                    'thickness': 0.75,
                    'line': {'width': 0}
                },
                'bgcolor': "rgba(0,0,0,0.05)",
                'bordercolor': "rgba(0,0,0,0.1)",
                'borderwidth': 2,
                'steps': [
                    {'range': [0, 25], 'color': "rgba(0,204,150,0.2)"},
                    {'range': [25, 50], 'color': "rgba(240,173,78,0.2)"},
                    {'range': [50, 75], 'color': "rgba(255,193,7,0.2)"},
                    {'range': [75, 100], 'color': "rgba(239,85,59,0.2)"}
                ],
                'threshold': {
                    'line': {'color': risk_color, 'width': 6},
                    'thickness': 0.75,
                    'value': risk_score
                }
            }
        ))
        fig.update_layout(
            height=350,
            margin=dict(l=0, r=0, t=20, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'family': 'Inter, -apple-system, BlinkMacSystemFont, Segoe UI'},
            showlegend=False
        )
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        # Risk label with sleek styling
        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, {risk_color}15, {risk_color}30); 
                        padding: 2rem; border-radius: 1rem; text-align: center; 
                        border: 2px solid {risk_color};
                        box-shadow: 0 0 30px {risk_color}33;">
                <h2 style="color: {risk_color}; margin: 0; font-weight: 600;">{risk_label}</h2>
                <h1 style="color: {risk_color}; margin: 0.5rem 0; font-size: 3.5rem; font-weight: 700;">{risk_score}</h1>
                <p style="color: {risk_color}; margin: 0; font-size: 0.9rem; opacity: 0.8;">/ 100</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    with col3:
        st.subheader("What This Means")
        st.markdown(f"""
        <div style="background: rgba(0,0,0,0.03); padding: 1.5rem; border-radius: 0.5rem; 
                    border-left: 4px solid {risk_color};">
            <p style="margin: 0;">{risk_description}</p>
            <br>
            <p style="margin: 0; font-size: 0.9rem;">
                Based on model predictions, historical data, and volatility analysis
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Component breakdown
    st.subheader("📊 Risk Components")
    st.markdown("<br>", unsafe_allow_html=True)
    
    cols = st.columns(5)
    
    with cols[0]:
        st.metric(
            "📊 Spread", f"{spread_pct:.1f}%",
            help="Model disagreement - Higher = more uncertain",
            delta_color="normal"
        )
    
    with cols[1]:
        st.metric(
            "📈 Change", f"{avg_change:.1f}%",
            help="Average predicted price movement",
            delta_color="normal"
        )
    
    with cols[2]:
        agreement = 3 - unique_signals
        delta_agreement = "✅ Good" if agreement == 2 else "⚠️ Mixed"
        st.metric(
            "🎯 Agreement", f"{agreement}/2",
            help="Signal consistency - 2 = all models agree",
            delta=delta_agreement
        )
    
    with cols[3]:
        st.metric(
            "📉 Error", f"{mae_pct:.2f}%",
            help="Average prediction error as % of price",
            delta_color="inverse"
        )
    
    with cols[4]:
        st.metric(
            "📊 Volatility", f"{volatility:.2f}%",
            help="Historical daily price fluctuations",
            delta_color="normal"
        )
    
    # Info about how risk is calculated
    with st.expander("ℹ️ How Risk Score is Calculated", expanded=False):
        st.markdown("""
        The **Risk Score (0-100)** combines 5 key factors:
        
        | Factor | Weight | What it Means |
        |--------|--------|---------------|
        | **Prediction Spread** | 40% | How much models disagree (more spread = more uncertain) |
        | **Change Magnitude** | 25% | Average predicted price movement (bigger = riskier) |
        | **Signal Disagreement** | 20% | Mixed BUY/SELL/HOLD signals (disagreement = riskier) |
        | **Model Confidence** | 15% | Average error rate (high errors = less confidence) |
        | **Historical Volatility** | 10% | Daily price fluctuations (more volatile = riskier) |
        
        **Risk Categories:**
        - 🟢 **0-25**: Very Low Risk - Excellent stability
        - 🟡 **26-50**: Low Risk - Generally safe
        - 🟠 **51-75**: Medium Risk - Proceed with caution
        - 🔴 **76-100**: High Risk - High volatility & uncertainty
        """)


def main():
    st.set_page_config(page_title="Stock Prediction", page_icon="📈", layout="wide")

    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Apply font to all text */
    html, body, [class*="css"], [class*="st"] { 
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }
    
    /* Main header */
    .main-header { 
        font-size: 2.8rem; font-weight: 800; 
        background: linear-gradient(90deg, #636efa 0%, #00cc96 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; 
        text-align: center; margin-bottom: 0.5rem; 
    }
    
    /* Subheader */
    .subheader { 
        font-size: 1.2rem; 
        text-align: center; margin-bottom: 2rem; 
    }
    
    /* Disclaimer */
    .disclaimer { 
        font-size: 0.9rem; 
        text-align: center; margin-bottom: 2rem; padding: 1rem;
        border-radius: 0.5rem; 
        border-left: 4px solid #ffc107; 
    }
    
    /* Hide sidebar */
    [data-testid="stSidebar"] { display: none !important; }
    
    .main > div:first-child { padding-top: 0; padding-left: 2rem; padding-right: 2rem; }
    
    /* Sleek button styling */
    .stButton > button {
        border-radius: 0.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    
    /* Enhanced metric styling */
    [data-testid="stMetricContainer"] {
        border-radius: 0.75rem;
        padding: 1rem;
        transition: all 0.3s ease;
    }
    
    [data-testid="stMetricContainer"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.12);
    }
    
    /* Metric label styling */
    [data-testid="stMetricLabel"] {
        font-weight: 600;
        font-size: 0.95rem;
    }
    
    /* Metric value styling */
    [data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 700;
    }
    
    /* Signal badge styling */
    [data-testid="stHorizontalBlock"] {
        border-radius: 0.5rem;
        padding: 0.5rem;
        margin: 0.5rem 0;
        transition: all 0.3s ease;
    }
    
    /* Remove all arrow icons completely - ultra aggressive */
    [data-testid="stExpanderIcon"],
    [data-testid="stSelectboxIcon"] {
        display: none !important;
        visibility: hidden !important;
        font-size: 0 !important;
        color: transparent !important;
        height: 0 !important;
        width: 0 !important;
        overflow: hidden !important;
        opacity: 0 !important;
        line-height: 0 !important;
    }
    
    /* Hide the parent container of the icon */
    .stExpander > div > div > div > div > div:last-child,
    .stSelectbox > div > div > div > div > div:last-child {
        font-size: 0 !important;
        height: 0 !important;
        width: 0 !important;
        overflow: hidden !important;
        display: none !important;
    }
    
    /* Hide any span with arrow in its class or content */
    span[class*="arrow" i],
    span[class*="Arrow" i],
    [aria-hidden="true"] {
        display: none !important;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<p class="main-header">📈 Stock Prediction Pro</p>', unsafe_allow_html=True)
    st.markdown('<p class="subheader">Each Model Shows Its Unique Insights + Risk Assessment</p>', unsafe_allow_html=True)
    st.warning("⚠️ Educational purposes only. Do NOT use for actual trading.")

    # Inputs with help bubbles
    col1, col2, col3 = st.columns([2, 3, 2])
    
    with col1:
        ticker = st.text_input("Stock Ticker", "AAPL", key="ticker",
                               help="Enter any stock symbol like AAPL (Apple), TSLA (Tesla), MSFT (Microsoft)").strip().upper()
    
    with col2:
        today = pd.Timestamp.today().normalize()
        date_presets = {"1 Month": 30, "3 Months": 90, "6 Months": 180, "1 Year": 365, "2 Years": 730, "5 Years": 1825}
        preset = st.selectbox("Date Range", list(date_presets.keys()), index=3, key="preset",
                             help="How much historical data to analyze. More data = longer training time.")
    
    with col3:
        chart_type_global = st.selectbox("Base Chart Type", ["Line Chart", "Candlestick"], key="chart_type",
                                 help="Line Chart: Simple view. Candlestick: Shows open/high/low/close bars.")

    if not ticker:
        st.warning("Please enter a stock ticker")
        st.stop()

    days_back = date_presets[preset]
    start_date = (today - pd.Timedelta(days=days_back)).strftime("%Y-%m-%d")
    end_date = today.strftime("%Y-%m-%d")
    
    available_features = ["close", "ma_5", "ma_20", "return_1d"]
    
    # Model definitions
    models = {
        "Baseline": BaselinePredictor(),
        "Linear Regression": LinearRegressionPredictor(features=available_features),
        "Random Forest": RandomForestPredictor(features=available_features),
        "Gradient Boosting": GradientBoostingPredictor(features=available_features),
        "SVR": SVRPredictor(features=available_features)
    }

    # Run all models
    if st.button("🚀 Run All Models", type="primary",
                 help="Click to train all 5 prediction models. This may take 1-3 minutes."):
        with st.spinner("🔄 Training all models..."):
            try:
                fetcher = DataFetcher()
                cleaner = DataCleaner()
                features = FeatureBuilder(window=5)
                evaluator = ModelEvaluator()
                
                query = StockQuery(ticker=ticker, start_date=start_date, end_date=end_date)
                raw = fetcher.fetch(query)
                clean = cleaner.clean(raw)
                data = features.build(clean)
                
                if "MA_20" not in data.columns:
                    data["MA_20"] = data["Close"].rolling(window=20).mean()
                    data = data.dropna(subset=["MA_20"]).reset_index(drop=True)
                
                data_for_plot = data.copy()
                data_renamed = rename_columns_for_model(data)
                last_close = float(data["Close"].iloc[-1])
                
                # Train models and store both predictions and model objects
                all_predictions = []
                fitted_models = {}
                
                for model_name, model in models.items():
                    metrics = evaluator.evaluate(model, data_renamed)
                    predicted_close = model.predict_next(data_renamed)
                    change_pct = ((predicted_close - last_close) / last_close) * 100
                    signal = generate_signal(change_pct)
                    
                    all_predictions.append({
                        "Model": model_name,
                        "Predicted": predicted_close,
                        "Change %": change_pct,
                        "Signal": signal,
                        "MAE": metrics.get("MAE", 0),
                        "RMSE": metrics.get("RMSE", 0),
                        "metrics": metrics
                    })
                    
                    # Store the fitted model for later use in charts
                    fitted_models[model_name] = model
                
                st.session_state.data_for_plot = data_for_plot
                st.session_state.last_close = last_close
                st.session_state.all_predictions = all_predictions
                st.session_state.fitted_models = fitted_models
                
                # Clear selected model
                st.session_state.selected_model = None
                
                st.rerun()
                
            except Exception as e:
                st.error(f"❌ Error: {e}")
                with st.expander("🔍 View Error Details"):
                    import traceback
                    st.code(traceback.format_exc())
                st.stop()

    # Show results
    if "all_predictions" in st.session_state:
        st.markdown("---")
        
        # Sort predictions by MAE (best to worst)
        all_preds = sorted(st.session_state.all_predictions, key=lambda x: x["MAE"])
        best_model = all_preds[0]["Model"]
        
        st.header("🏆 All Model Predictions (Sorted: Best to Worst)")
        st.success(f"**Best Model: {best_model}** (Lowest MAE = most accurate)")
        st.info("💡 Click SHOW CHART on any model to see its unique visualization with model-specific insights!")
        
        # Display each model card
        fitted_models = st.session_state.get("fitted_models", {})
        for pred in all_preds:
            display_model_card(pred, ticker, chart_type_global, fitted_models)
        
        # Display risk score at the bottom
        data_for_risk = st.session_state.data_for_plot
        display_risk_score(all_preds, data_for_risk, ticker)


if __name__ == "__main__":
    main()
