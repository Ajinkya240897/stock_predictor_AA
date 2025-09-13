# stock_predictor_ap_final.py
"""
Stock Predictor by AP - Final
- Clean, simple UI: only Stock ticker, FMP API key (optional), Own stock checkbox + purchase price (optional), Analyze button.
- Forecast horizons: 3d, 15d, 3m, 6m, 1y, 3y, 5y.
- Models used (safe & robust): ARIMA (statsmodels, if available), Holt-Winters, GBM (median log-returns), valuation anchors (sector P/E * EPS or Gordon terminal).
- Ensemble per-horizon with horizon-aware weights.
- Back-of-model confidence: based on in-sample ARIMA fit RMSE and recent volatility; directional consistency metric.
- Outputs: For each horizon - Current price, Expected price, Implied return (%), Recommendation (BUY/HOLD/SELL or STRONG BUY...), Explanation, Suggested hold period (months), If-owned guidance, If-new-buy guidance, Short commentary.
- UI hides advanced/debug info in an expander. Designed for basic users.
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
from datetime import datetime

# Optional advanced import for ARIMA/Holt-Winters
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    STATS = True
except Exception:
    STATS = False

st.set_page_config(page_title="Stock Predictor by AP (Final)", layout="wide")
st.title("Stock Predictor — by AP (Final)")
st.markdown("Minimal inputs. Enter an Indian stock ticker (e.g., `TCS` or `TCS.NS`). Paste FMP API key (optional). Optionally mark if you already own the stock and enter purchase price. Click **Analyze**.")

# --- Inputs (clean UI) ---
c1, c2, c3 = st.columns([3,2,1])
with c1:
    user_ticker = st.text_input("Stock ticker (Indian stocks only)", value="TCS")
with c2:
    fmp_api = st.text_input("FMP API Key (optional)", type="password")
with c3:
    analyze = st.button("Analyze")

# Small, non-intrusive ownership inputs (still simple)
own_col, price_col = st.columns([1,1])
with own_col:
    own_stock = st.checkbox("I own this stock", value=False)
with price_col:
    purchase_price = st.text_input("If owned — purchase price (optional)", value="")

# Hidden advanced/debug in an expander
with st.expander("Advanced / Debug (hidden) — open only if needed", expanded=False):
    st.write("Advanced information and model diagnostics will appear here when you expand. Default UI is intentionally minimal.")

# --- Helpers ---
def try_variants(ticker):
    t = ticker.strip()
    if not t:
        return None, {}, []
    variants = [t]
    if not (t.upper().endswith(".NS") or t.upper().endswith(".BO")):
        variants += [t + ".NS", t + ".BO"]
    if t.isdigit() and not t.upper().endswith(".BO"):
        variants.append(t + ".BO")
    seen = set(); variants = [v for v in variants if not (v in seen or seen.add(v))]
    for v in variants:
        try:
            tk = yf.Ticker(v)
            info = {}
            try:
                info = tk.info or {}
            except Exception:
                info = {}
            if info and (info.get("regularMarketPrice") or info.get("previousClose") or info.get("longName")):
                return tk, info, variants
        except Exception:
            continue
    return None, {}, variants

def fmp_profile_lookup(symbol, api_key):
    if not api_key: return {}
    base = symbol.split(".")[0] if "." in symbol else symbol
    for c in (base, "NSE:" + base, "BSE:" + base):
        try:
            url = f"https://financialmodelingprep.com/api/v3/profile/{c}?apikey={api_key}"
            r = requests.get(url, timeout=8)
            if r.status_code == 200:
                j = r.json()
                if isinstance(j, list) and len(j)>0:
                    out = j[0]; out['_query']=c
                    return out
        except Exception:
            continue
    return {}

def fmp_peers_pe_median(symbol, api_key):
    out = {'pe_list':[], 'industry':None}
    prof = fmp_profile_lookup(symbol, api_key)
    industry = prof.get('industry') or prof.get('sector')
    out['industry'] = industry
    if not industry:
        return out
    try:
        url = f"https://financialmodelingprep.com/api/v3/stock-screener?industry={requests.utils.requote_uri(industry)}&limit=100&apikey={api_key}"
        r = requests.get(url, timeout=8)
        if r.status_code == 200:
            for comp in r.json():
                try:
                    p = comp.get('pe')
                    if p and p>0: out['pe_list'].append(float(p))
                except: pass
    except: pass
    return out

def safe_float(x):
    try: return float(x)
    except: return np.nan

# modeling helpers
def gbm_expected(S0, logret_series, days):
    if len(logret_series) < 5:
        mu = 0.0
    else:
        mu = float(logret_series.median())
    return S0 * np.exp(mu * days)

def arima_preds_safe(series, steps):
    if not STATS or len(series) < 30:
        return None, None
    try:
        model = ARIMA(series, order=(5,1,0))
        res = model.fit()
        preds = res.forecast(steps=steps)
        # compute in-sample RMSE as a basic confidence metric
        fitted = res.fittedvalues
        rmse = float(np.sqrt(np.mean((series[len(series)-len(fitted):] - fitted)**2)))
        return np.array(preds), rmse
    except Exception:
        try:
            model = ARIMA(series, order=(1,1,1))
            res = model.fit()
            preds = res.forecast(steps=steps)
            fitted = res.fittedvalues
            rmse = float(np.sqrt(np.mean((series[len(series)-len(fitted):] - fitted)**2)))
            return np.array(preds), rmse
        except Exception:
            return None, None

def holt_winters_safe(series, steps):
    if not STATS or len(series) < 20:
        return None
    try:
        model = ExponentialSmoothing(series, trend='add', seasonal=None, initialization_method="estimated")
        fit = model.fit(optimized=True)
        preds = fit.forecast(steps)
        return np.array(preds)
    except Exception:
        return None

def gordon_terminal(eps, growth_pct, wacc=0.10):
    if eps is None or np.isnan(eps): return None
    g = (growth_pct/100.0) if not np.isnan(growth_pct) else 0.06
    if g >= wacc:
        g = max(0.02, wacc - 0.01)
    try:
        return eps * (1 + g) / (wacc - g)
    except:
        return None

def ensemble(price, arima_vals, arima_rmse, hw_vals, gbm_val, valuation, days, horizon_type):
    # horizon_type: 'short','mid','long' -> adjust weights
    if horizon_type == 'short':
        weights = {'arima':0.3, 'hw':0.15, 'gbm':0.4, 'val':0.15}
    elif horizon_type == 'mid':
        weights = {'arima':0.4, 'hw':0.2, 'gbm':0.2, 'val':0.2}
    else:
        weights = {'arima':0.25, 'hw':0.2, 'gbm':0.15, 'val':0.4}
    vals = []; tw = 0.0
    if arima_vals is not None and len(arima_vals)>=days:
        vals.append((arima_vals[days-1], weights['arima'])); tw += weights['arima']
    if hw_vals is not None and len(hw_vals)>=days:
        vals.append((hw_vals[days-1], weights['hw'])); tw += weights['hw']
    if gbm_val is not None:
        vals.append((gbm_val, weights['gbm'])); tw += weights['gbm']
    if valuation is not None:
        vals.append((valuation, weights['val'])); tw += weights['val']
    if tw == 0: return None, 0.0
    weighted = sum(v*w for v,w in vals) / tw
    # confidence: base on arima_rmse (if present) and recent volatility
    conf = 0.5
    if arima_rmse is not None and price>0:
        # lower rmse relative to price => higher confidence
        rel = max(0.0, 1.0 - min(1.0, arima_rmse / price))
        conf = 0.4 + 0.6 * rel  # range ~0.4-1.0
    return weighted, conf

def score_from_fundamentals(roe, pe, de, eps, net_cagr, mom1y):
    def normalize(v, vmin, vmax, default=0.5):
        try:
            if v is None or (isinstance(v,float) and np.isnan(v)): return default
            return min(1.0, max(0.0, (v - vmin) / (vmax - vmin)))
        except:
            return default
    s_roe = normalize(roe, -10,50,0.5)
    s_pe = 1.0 - normalize(pe,5,80,0.5)
    s_de = 1.0 - normalize(de,0,3,0.5)
    s_cagr = normalize(net_cagr,-50,100,0.5)
    s_mom = normalize(mom1y,-80,200,0.5)
    score = (s_roe*0.3 + s_pe*0.2 + s_de*0.1 + s_cagr*0.2 + s_mom*0.2) * 100.0
    return score

def recommendation_logic(upside_pct, score_pct, confidence):
    # combine upside, fundamentals score, and model confidence
    if upside_pct is None:
        return "NO SIGNAL", "Insufficient data to form a signal.", 0, "Avoid buying until data complete"
    # adjust thresholds by confidence
    conf_adj = max(0.5, confidence)  # ensure at least 0.5
    # effective upside threshold scales with confidence
    if score_pct >= 75 and (upside_pct * conf_adj) > 25:
        return "STRONG BUY", "High fundamentals and large upside", 12, "Buy now — long term"
    if score_pct >= 60 and (upside_pct * conf_adj) > 12:
        return "BUY", "Good fundamentals and meaningful upside", 9, "Buy now — mid term"
    if score_pct >= 50 and (upside_pct * conf_adj) > 5:
        return "CAUTIOUS BUY", "Moderate fundamentals; consider phased entries", 6, "Buy in tranches"
    if (upside_pct * conf_adj) > 0 and score_pct >= 40:
        return "HOLD", "Small upside and neutral fundamentals", 3, "Hold if owned; avoid new large buys"
    if upside_pct < -8 or score_pct < 35:
        return "SELL / AVOID", "Negative expected return or weak fundamentals", 0, "Do not buy; consider selling if owned"
    return "NO CLEAR SIGNAL", "Mixed signals", 0, "Avoid buying until clearer signal"

# ---- Analysis workflow ----
if analyze:
    if not user_ticker or user_ticker.strip() == "":
        st.error("Please enter a stock ticker (e.g., TCS or TCS.NS).")
        st.stop()

    st.info("Resolving ticker and fetching data...")
    tk, info, tried = try_variants(user_ticker.strip())

    if not info:
        st.error("No data found for ticker variants. Try explicit ticker with .NS or .BO suffix.")
        st.stop()

    # current price and basic checks
    price = info.get('regularMarketPrice') or info.get('previousClose')
    try:
        price = float(price)
    except:
        st.error("Current price unavailable.")
        st.stop()

    # fundamentals from Yahoo
    trailingPE = info.get('trailingPE') or info.get('forwardPE')
    roe = info.get('returnOnEquity')
    if roe is not None:
        try: roe = float(roe) * 100.0
        except: pass
    de = info.get('debtToEquity')
    eps = info.get('epsTrailingTwelveMonths') or info.get('trailingEps') or None

    # compute 3y net income CAGR if possible
    net_cagr = np.nan
    try:
        fin = tk.financials
        if isinstance(fin, pd.DataFrame) and fin.shape[0] > 0:
            idx=None
            for c in ['Net Income','NetIncome','Net Income Applicable To RE','Net Income/(Loss)']:
                if c in fin.index: idx=c; break
            if not idx: idx = fin.index[-1]
            s = fin.loc[idx].dropna(); vals=list(s.values)
            if len(vals) >=4:
                last=float(vals[0]); fourth=float(vals[3])
                if fourth!=0: net_cagr = ((last / fourth) ** (1.0/3.0) - 1.0) * 100.0
            elif len(vals) >=2:
                last=float(vals[0]); prev=float(vals[1])
                if prev!=0: net_cagr = ((last / prev) - 1.0) * 100.0
    except:
        net_cagr = np.nan

    # historical prices
    try:
        hist = tk.history(period="5y")
        close = hist['Close'].dropna()
        logret = np.log(close / close.shift(1)).dropna()
    except:
        close = pd.Series(dtype=float); logret = pd.Series(dtype=float)

    mom1y = np.nan
    try:
        if len(close) >= 252:
            mom1y = (close.iloc[-1] / close.iloc[-252] - 1.0) * 100.0
    except:
        mom1y = np.nan

    # use FMP to fill missing fundamentals & get sector PE
    sector_pe_median = None
    fmp_prof = {}
    if fmp_api:
        try:
            fmp_prof = fmp_profile_lookup(user_ticker.strip(), fmp_api)
            if fmp_prof:
                if (not trailingPE) and fmp_prof.get('price') and fmp_prof.get('eps'):
                    try: trailingPE = float(fmp_prof.get('price')) / float(fmp_prof.get('eps'))
                    except: pass
                if (not roe) and fmp_prof.get('returnOnEquity') is not None:
                    try: roe = float(fmp_prof.get('returnOnEquity')) * 100.0
                    except: pass
                if (not de) and fmp_prof.get('debtToEquity') is not None:
                    try: de = float(fmp_prof.get('debtToEquity'))
                    except: pass
                if (not eps) and fmp_prof.get('eps') is not None:
                    try: eps = float(fmp_prof.get('eps'))
                    except: pass
                peers = fmp_peers_pe_median(user_ticker.strip(), fmp_api)
                if peers and peers.get('pe_list'):
                    sector_pe_median = float(pd.Series(peers['pe_list']).median())
        except:
            pass

    pe_val = safe_float(trailingPE); roe_val = safe_float(roe); de_val = safe_float(de); eps_val = safe_float(eps)

    # score from fundamentals + momentum
    score_pct = score_from_fundamentals(roe_val, pe_val, de_val, eps_val, net_cagr, mom1y)

    # horizons
    horizons = [
        ('3 days', 3, 'short'),
        ('15 days', 15, 'short'),
        ('3 months', 63, 'mid'),
        ('6 months', 126, 'mid'),
        ('1 year', 252, 'mid'),
        ('3 years', 252*3, 'long'),
        ('5 years', 252*5, 'long'),
    ]

    max_days = max(d for _,d,_ in horizons)
    arima_vals, arima_rmse = (None, None)
    hw_vals = None
    if len(close) > 0:
        steps = min(max_days, 252)  # limit advanced forecasts to 1 year; longer horizons rely more on valuation/growth
        arima_vals, arima_rmse = arima_preds_safe(close.values, steps)
        hw_vals = holt_winters_safe(close.values, steps)

    results = []
    for name, days, htype in horizons:
        gbm_val = gbm_expected(price, logret.tail(252) if len(logret)>=252 else logret, days)
        # valuation anchor
        valuation = None
        if (not np.isnan(eps_val)) and sector_pe_median and sector_pe_median>0:
            valuation = eps_val * sector_pe_median
        else:
            valuation = gordon_terminal(eps_val, net_cagr if not np.isnan(net_cagr) else 6.0)
        final_target, confidence = ensemble(price, arima_vals, arima_rmse, hw_vals, gbm_val, valuation, days, htype)
        implied_pct = (final_target / price - 1.0) * 100.0 if (final_target and price>0) else None
        rec_label, rec_expl, hold_months, buy_timing = recommendation_logic(implied_pct, score_pct, confidence)
        # commentary: simple technical signals
        commentary = []
        try:
            if len(close) >= 50:
                ma50 = float(close.rolling(window=50).mean().iloc[-1]); ma200 = float(close.rolling(window=200).mean().iloc[-1]) if len(close)>=200 else None
                if ma200 and ma50 > ma200:
                    commentary.append("Trend: 50-day MA above 200-day MA (long-term bullish)")
                elif ma200:
                    commentary.append("Trend: 50-day MA below 200-day MA (long-term bearish)")
        except:
            pass
        fundamentals_note = f"Fundamentals score {score_pct:.1f}/100; ROE={roe_val if not np.isnan(roe_val) else 'N/A'}, P/E={pe_val if not np.isnan(pe_val) else 'N/A'}, D/E={de_val if not np.isnan(de_val) else 'N/A'}"
        commentary.append(fundamentals_note)
        if valuation is not None:
            commentary.append(f"Valuation anchor: ₹{valuation:.2f}")
        if implied_pct is not None:
            commentary.append(f"Ensemble implied return for {name}: {implied_pct:.2f}%")
        # If user owns the stock, provide hold/sell guidance relative to purchase price (if provided)
        own_guidance = ""
        if own_stock and purchase_price.strip() != "":
            try:
                pprice = float(purchase_price)
                current_pl = (price / pprice - 1.0) * 100.0
                own_guidance = f"Your position P/L today: {current_pl:.2f}%. Recommendation: {rec_label}. Suggested hold: {hold_months} months."
            except:
                own_guidance = f"Recommendation: {rec_label}. Suggested hold: {hold_months} months."
        else:
            own_guidance = buy_timing
        results.append({
            'horizon': name,
            'current': price,
            'expected': final_target,
            'implied_pct': implied_pct,
            'recommendation': rec_label,
            'explanation': rec_expl,
            'hold_months': hold_months,
            'buy_timing': buy_timing,
            'confidence': confidence,
            'commentary': commentary,
            'own_guidance': own_guidance
        })

    # ---- DISPLAY ----
    st.success(f"Resolved: {info.get('symbol') if info.get('symbol') else tried[0]}    Current price: ₹{price:.2f}")

    display_rows = []
    for r in results:
        display_rows.append({
            "Horizon": r['horizon'],
            "Current Price": f"₹{r['current']:.2f}",
            "Expected Price": (f"₹{r['expected']:.2f}" if r['expected'] is not None else "N/A"),
            "Implied Return (%)": (f"{r['implied_pct']:.2f}%" if r['implied_pct'] is not None else "N/A"),
            "Recommendation": r['recommendation'],
            "Confidence": f"{r['confidence']:.2f}"
        })

    st.dataframe(pd.DataFrame(display_rows), use_container_width=True)

    for r in results:
        st.markdown(f"### {r['horizon']} — {r['recommendation']}  (Confidence {r['confidence']:.2f})")
        left, right = st.columns([2,1])
        with left:
            st.write("Current price:", f"₹{r['current']:.2f}")
            st.write("Expected price:", f"₹{r['expected']:.2f}" if r['expected'] is not None else "N/A")
            st.write("Implied return:", f"{r['implied_pct']:.2f}%" if r['implied_pct'] is not None else "N/A")
            st.write("Recommendation:", r['recommendation'])
            st.write("Reason:", r['explanation'])
            st.write("Suggested hold (months):", r['hold_months'])
            st.write("If you want to buy now:", r['buy_timing'])
            st.write("If you already own this stock:", r['own_guidance'])
        with right:
            st.write("Commentary:")
            for c in r['commentary']:
                st.write("-", c)

    # advanced diagnostics hidden
    with st.expander("Model diagnostics & raw data (hidden)"):
        st.write("Tried symbols:", tried)
        st.write("Yahoo info snippet:", {k: info.get(k) for k in ['symbol','longName','exchange','regularMarketPrice']})
        st.write("Fundamentals from Yahoo/FMP:", {"PE": pe_val, "ROE": roe_val, "D/E": de_val, "EPS": eps_val, "NetCAGR": net_cagr})
        st.write("ARIMA available:", STATS, "ARIMA in-sample RMSE:", arima_rmse)
        st.write("ARIMA preds length:", len(arima_vals) if arima_vals is not None else 0)
        st.write("Holt-Winters preds length:", len(hw_vals) if hw_vals is not None else 0)
        st.write("Notes: Confidence is a heuristic combining ARIMA fit quality and model availability. Long-horizon forecasts rely more on valuation anchors.")

    st.info("This tool is a decision-support system: use as a screening aid and combine with your own research. Not financial advice.")

