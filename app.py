import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
import yfinance as yf

st.title("📉 Value at Risk (VaR) Dashboard")

st.write(
    "Estimate potential one-day portfolio losses "
    "using Parametric and Historical Simulation methods."
)

# Sidebar controls
ticker = st.sidebar.text_input("Ticker", value="AAPL").upper()
confidence_level = st.sidebar.slider(
    "Confidence Level",
    0.90,
    0.99,
    0.95,
    0.01
)

portfolio_value = st.sidebar.number_input(
    "Portfolio Value ($)",
    value=10000,
    step=1000
)

# Download stock data and calculate returns
@st.cache_data
def get_returns(ticker):
    data = yf.download(ticker, period="3y")

    if data.empty:
        return None

    returns = data["Close"].squeeze().pct_change().dropna()

    return returns


returns = get_returns(ticker)

if returns is None or len(returns) < 30:
    st.error(
        f"Couldn't find enough data for '{ticker}'. "
        "Check the ticker symbol and try again."
    )
    st.stop()

# Parametric VaR
mean_return = returns.mean()
std_return = returns.std()

z_score = norm.ppf(1 - confidence_level)

parametric_var = mean_return + z_score * std_return

# Historical VaR
historical_var = returns.quantile(1 - confidence_level)

# Dollar VaR
parametric_dollar = abs(portfolio_value * parametric_var)
historical_dollar = abs(portfolio_value * historical_var)

# Display results
col1, col2 = st.columns(2)

col1.metric(
    "Parametric VaR",
    f"${parametric_dollar:,.2f}",
    f"{parametric_var:.2%}"
)

col2.metric(
    "Historical VaR",
    f"${historical_dollar:,.2f}",
    f"{historical_var:.2%}"
)

# Chart
fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(
    returns,
    bins=50,
    alpha=0.7,
    edgecolor="black"
)

ax.axvline(
    parametric_var,
    linestyle="--",
    linewidth=2,
    label=f"Parametric VaR: {parametric_var:.2%}"
)

ax.axvline(
    historical_var,
    linestyle="--",
    linewidth=2,
    label=f"Historical VaR: {historical_var:.2%}"
)

ax.set_title(f"{ticker} Daily Returns Distribution")
ax.set_xlabel("Daily Return")
ax.set_ylabel("Frequency")
ax.legend()

st.pyplot(fig)

st.caption(
    "Parametric VaR assumes normally distributed returns. "
    "Historical VaR uses observed historical returns."
)