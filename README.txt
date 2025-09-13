Stock Predictor by AP - Final (ready to upload)

Files:
- stock_predictor_ap_final.py
- requirements.txt
- README.txt

Deploy steps (mobile-friendly):
1. Create a new GitHub repository (e.g., stock_predictor_by_AP_final).
2. Upload these three files to the repo (Create new file -> paste code, or Upload files).
3. On Streamlit Cloud (share.streamlit.io), create a new app: select repository, branch = main, main file = stock_predictor_ap_final.py, deploy.
4. Open the deployed app, paste your FinancialModelingPrep API key (optional), enter an Indian stock ticker (e.g., TCS or TCS.NS), optionally tick 'I own this stock' and enter purchase price, then click Analyze.

Notes:
- statsmodels is required for ARIMA/Holt-Winters. It is included in requirements to improve accuracy. If Streamlit Cloud fails installing statsmodels, the app will still run but without ARIMA/HW forecasts (fallback to GBM + valuation).
- For even better accuracy, consider enabling pmdarima, xgboost, and tensorflow in the environment (requires larger build time). I can provide an 'advanced requirements' file if you want to enable them later.
- Do NOT commit your FMP API key to GitHub.
