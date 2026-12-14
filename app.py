import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from dataclasses import dataclass
from typing import Dict, List, Tuple


st.set_page_config(page_title="USA Stock Valuation V3.1", layout="wide")


# =========================
# Helpers
# =========================

def clamp(value, low, high):
    return max(low, min(high, value))


def safe_float(x, default=np.nan):
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def format_money(x, currency="$"):
    if x is None or pd.isna(x):
        return "n/d"
    return f"{currency}{x:,.2f}"


def format_pct(x):
    if x is None or pd.isna(x):
        return "n/d"
    return f"{x * 100:.1f}%"


def latest_two_values(series: pd.Series) -> Tuple[float, float]:
    clean = series.dropna()
    if len(clean) == 0:
        return np.nan, np.nan
    if len(clean) == 1:
        return safe_float(clean.iloc[0]), np.nan
    return safe_float(clean.iloc[0]), safe_float(clean.iloc[1])


def normalize_label(label: str) -> str:
    return str(label).lower().strip().replace("_", " ")


def find_series_by_keywords(df: pd.DataFrame, keyword_groups: List[List[str]]):
    if df is None or df.empty:
        return None

    for idx in df.index:
        label = normalize_label(idx)
        for group in keyword_groups:
            if all(word in label for word in group):
                return df.loc[idx]
    return None


def first_valid(*values, default=np.nan):
    for v in values:
        if v is None:
            continue
        if isinstance(v, (int, float, np.integer, np.floating)):
            if not pd.isna(v):
                return v
        else:
            try:
                if not pd.isna(v):
                    return v
            except Exception:
                return v
    return default


def first_nonempty(*values, default="n/d"):
    for v in values:
        if v is None:
            continue
        if str(v).strip() != "":
            return v
    return default


# =========================
# Price extraction
# =========================

def get_price_from_ticker(tk) -> float:
    try:
        fast_info = getattr(tk, "fast_info", None)
        if fast_info:
            for key in [
                "lastPrice",
                "last_price",
                "regularMarketPrice",
                "regular_market_price",
                "previousClose",
            ]:
                try:
                    value = fast_info.get(key) if hasattr(fast_info, "get") else fast_info[key]
                    value = safe_float(value)
                    if not pd.isna(value) and value > 0:
                        return value
                except Exception:
                    pass
    except Exception:
        pass

    try:
        info = tk.info or {}
        for key in ["currentPrice", "regularMarketPrice", "previousClose", "open"]:
            value = safe_float(info.get(key))
            if not pd.isna(value) and value > 0:
                return value
    except Exception:
        pass

    try:
        hist = tk.history(period="5d", auto_adjust=False)
        if hist is not None and not hist.empty and "Close" in hist.columns:
            close_series = hist["Close"].dropna()
            if len(close_series) > 0:
                value = safe_float(close_series.iloc[-1])
                if not pd.isna(value) and value > 0:
                    return value
    except Exception:
        pass

    return np.nan


# =========================
# FMP fallback
# =========================

def get_fmp_api_key():
    try:
        return st.secrets.get("FMP_API_KEY", "").strip()
    except Exception:
        return ""


def fmp_get_json(path: str, params: Dict = None):
    api_key = get_fmp_api_key()
    if not api_key:
        return None

    url = f"https://financialmodelingprep.com/api/v3/{path}"
    query = {"apikey": api_key}
    if params:
        query.update(params)

    try:
        r = requests.get(url, params=query, timeout=20)
        if r.status_code != 200:
            return None
        return r.json()
    except Exception:
        return None


def get_fmp_company_data(ticker: str) -> Dict:
    data = {
        "company_name": None,
        "sector": None,
        "industry": None,
        "currency": None,
        "price": np.nan,
        "market_cap": np.nan,
        "enterprise_value": np.nan,
        "shares_outstanding": np.nan,
        "beta": np.nan,
        "revenue_ttm": np.nan,
        "revenue_prev": np.nan,
        "operating_income_ttm": np.nan,
        "free_cash_flow_ttm": np.nan,
        "net_income_ttm": np.nan,
        "cash": np.nan,
        "debt": np.nan,
    }

    profile = fmp_get_json(f"profile/{ticker}")
    if isinstance(profile, list) and len(profile) > 0 and isinstance(profile[0], dict):
        p = profile[0]
        data["company_name"] = p.get("companyName")
        data["sector"] = p.get("sector")
        data["industry"] = p.get("industry")
        data["currency"] = p.get("currency")
        data["price"] = safe_float(p.get("price"))
        data["market_cap"] = safe_float(p.get("mktCap"))
        data["beta"] = safe_float(p.get("beta"))

    enterprise_values = fmp_get_json(f"enterprise-values/{ticker}", {"limit": 1})
    if isinstance(enterprise_values, list) and len(enterprise_values) > 0 and isinstance(enterprise_values[0], dict):
        ev = enterprise_values[0]
        data["enterprise_value"] = safe_float(ev.get("enterpriseValue"))
        data["shares_outstanding"] = safe_float(ev.get("numberOfShares"))
        data["market_cap"] = first_valid(data["market_cap"], safe_float(ev.get("marketCapitalization")))
        data["price"] = first_valid(data["price"], safe_float(ev.get("stockPrice")))

    income_stmt = fmp_get_json(f"income-statement/{ticker}", {"limit": 2})
    if isinstance(income_stmt, list) and len(income_stmt) > 0 and isinstance(income_stmt[0], dict):
        latest = income_stmt[0]
        data["revenue_ttm"] = safe_float(latest.get("revenue"))
        data["operating_income_ttm"] = safe_float(latest.get("operatingIncome"))
        data["net_income_ttm"] = safe_float(latest.get("netIncome"))

        if len(income_stmt) > 1 and isinstance(income_stmt[1], dict):
            prev = income_stmt[1]
            data["revenue_prev"] = safe_float(prev.get("revenue"))

    cashflow = fmp_get_json(f"cash-flow-statement/{ticker}", {"limit": 1})
    if isinstance(cashflow, list) and len(cashflow) > 0 and isinstance(cashflow[0], dict):
        cf = cashflow[0]
        data["free_cash_flow_ttm"] = safe_float(cf.get("freeCashFlow"))

    balance_sheet = fmp_get_json(f"balance-sheet-statement/{ticker}", {"limit": 1})
    if isinstance(balance_sheet, list) and len(balance_sheet) > 0 and isinstance(balance_sheet[0], dict):
        bs = balance_sheet[0]
        data["cash"] = first_valid(
            safe_float(bs.get("cashAndCashEquivalents")),
            safe_float(bs.get("cashAndShortTermInvestments")),
            safe_float(bs.get("cashAndCashEquivalentsAtCarryingValue")),
        )
        data["debt"] = first_valid(
            safe_float(bs.get("totalDebt")),
            safe_float(bs.get("shortTermDebt")),
        )

    quote = fmp_get_json(f"quote/{ticker}")
    if isinstance(quote, list) and len(quote) > 0 and isinstance(quote[0], dict):
        q = quote[0]
        data["price"] = first_valid(data["price"], safe_float(q.get("price")))
        data["market_cap"] = first_valid(data["market_cap"], safe_float(q.get("marketCap")))
        data["shares_outstanding"] = first_valid(data["shares_outstanding"], safe_float(q.get("sharesOutstanding")))

    return data


# =========================
# Bilingual text layer
# =========================

TEXT = {
    "pl": {
        "title": "Wycena spółek USA — V3.1",
        "caption": "DCF + P/FCF + reverse DCF + automatyczny fallback źródeł danych",
        "input_label": "Wpisz ticker albo nazwę spółki",
        "button": "Policz wycenę",
        "sidebar_title": "Ustawienia modelu",
        "manual_title": "Ręczne założenia",
        "auto_mode": "Użyj automatycznych założeń modelu",
        "price": "Cena",
        "fair_value": "Fair value",
        "rating": "Ocena",
        "quality": "Jakość",
        "confidence": "Wiarygodność danych",
        "simple_decision": "Prosty wniosek",
        "description": "Opis i ocena",
        "inputs": "Podstawowe dane wejściowe",
        "scenarios": "Scenariusze DCF",
        "valuation": "Wycena końcowa",
        "forecast": "Prognoza FCF — scenariusz bazowy",
        "sensitivity": "Tabela wrażliwości — fair value",
        "check_next": "Co sprawdzić dalej przed inwestycją",
        "warning": "To jest model analityczny, nie rekomendacja inwestycyjna. Nie daje pewności 99%. Ma pomóc zrozumieć, czy spółka wygląda tanio czy drogo przy danych założeniach.",
        "should_consider_yes": "TAK — warto rozważyć głębszą analizę",
        "should_consider_maybe": "MOŻE — wygląda ciekawie, ale wymaga dodatkowej weryfikacji",
        "should_consider_no": "RACZEJ NIE TERAZ — wycena nie daje wyraźnego marginesu bezpieczeństwa",
        "undervalued_strong": "mocno niedowartościowana",
        "undervalued": "umiarkowanie niedowartościowana",
        "neutral": "neutralna",
        "overvalued": "umiarkowanie przewartościowana",
        "overvalued_strong": "mocno przewartościowana",
        "high_quality": "wysoka jakość",
        "good_quality": "dobra jakość",
        "medium_quality": "średnia jakość",
        "low_quality": "niska jakość",
        "buy_expl": "Model sugeruje, że cena jest wyraźnie niższa od wartości godziwej i biznes wygląda jakościowo dobrze.",
        "maybe_expl": "Model pokazuje pewien potencjał, ale potrzeba dodatkowego sprawdzenia ryzyk i jakości danych.",
        "no_expl": "Model nie pokazuje wystarczającego marginesu bezpieczeństwa lub jakość danych / biznesu jest zbyt słaba.",
        "check_items": [
            "Sprawdź ostatni raport kwartalny i roczny: czy przychody i marże dalej rosną.",
            "Sprawdź guidance zarządu: czy spółka sama potwierdza dalszy wzrost.",
            "Sprawdź, czy wzrost FCF nie wynika tylko z jednorazowych zdarzeń.",
            "Sprawdź zadłużenie i emisję nowych akcji.",
            "Sprawdź, czy rynek nie oczekuje zbyt perfekcyjnego scenariusza.",
            "Porównaj spółkę z 3–5 konkurentami z tej samej branży.",
            "Przeczytaj call transcript lub podsumowanie wyników.",
            "Sprawdź koncentrację klientów i główne ryzyka regulacyjne / technologiczne."
        ],
        "impossible_99": "Nie da się uzyskać 99% pewności. Najbliżej temu podejdziesz, jeśli oprócz wyceny sprawdzisz wyniki, guidance, przewagi konkurencyjne, zadłużenie, rozwodnienie i ryzyka branżowe.",
        "error_hint": "Spróbuj wpisać ticker, np. NVDA, MSFT, META, GOOGL, AMZN, CRDO.",
        "revenue_error": "Nie udało się pobrać przychodów ani z głównego, ani z zapasowego źródła danych.",
        "missing_shares_error": "Nie udało się pobrać liczby akcji ani z głównego, ani z zapasowego źródła danych.",
        "data_source_note": "Aplikacja najpierw próbuje pobrać dane z Yahoo Finance, a brakujące pola uzupełnia z Financial Modeling Prep.",
    },
    "en": {
        "title": "US Stock Valuation — V3.1",
        "caption": "DCF + P/FCF + reverse DCF + automatic multi-source fallback",
        "input_label": "Enter ticker or company name",
        "button": "Run valuation",
        "sidebar_title": "Model settings",
        "manual_title": "Manual assumptions",
        "auto_mode": "Use automatic model assumptions",
        "price": "Price",
        "fair_value": "Fair value",
        "rating": "Rating",
        "quality": "Quality",
        "confidence": "Data confidence",
        "simple_decision": "Simple decision",
        "description": "Description and assessment",
        "inputs": "Key inputs",
        "scenarios": "DCF scenarios",
        "valuation": "Final valuation",
        "forecast": "FCF forecast — base scenario",
        "sensitivity": "Sensitivity table — fair value",
        "check_next": "What to check next before investing",
        "warning": "This is an analytical model, not investment advice. It does not give 99% certainty. It is meant to help you understand whether the stock looks cheap or expensive under the chosen assumptions.",
        "should_consider_yes": "YES — worth deeper analysis",
        "should_consider_maybe": "MAYBE — interesting, but needs more verification",
        "should_consider_no": "PROBABLY NOT NOW — valuation does not offer a clear margin of safety",
        "undervalued_strong": "strongly undervalued",
        "undervalued": "moderately undervalued",
        "neutral": "neutral",
        "overvalued": "moderately overvalued",
        "overvalued_strong": "strongly overvalued",
        "high_quality": "high quality",
        "good_quality": "good quality",
        "medium_quality": "average quality",
        "low_quality": "low quality",
        "buy_expl": "The model suggests the current price is clearly below fair value and the business quality looks solid.",
        "maybe_expl": "The model shows some upside, but the risks and data quality need more verification.",
        "no_expl": "The model does not show enough margin of safety, or the business / data quality is too weak.",
        "check_items": [
            "Read the latest quarterly and annual reports: are revenue and margins still growing?",
            "Check management guidance: does the company itself confirm future growth?",
            "Check whether FCF growth comes from recurring business, not one-off effects.",
            "Check debt levels and share dilution.",
            "Check whether the market is already pricing in a near-perfect scenario.",
            "Compare the company with 3–5 peers in the same industry.",
            "Read the earnings call transcript or summary.",
            "Check customer concentration and the main regulatory / technology risks."
        ],
        "impossible_99": "You cannot get 99% certainty in stocks. The closest you can get is combining valuation with checks on results, guidance, competitive advantages, debt, dilution, and industry risks.",
        "error_hint": "Try entering a ticker, for example NVDA, MSFT, META, GOOGL, AMZN, CRDO.",
        "revenue_error": "Could not retrieve revenue from either the primary or fallback data source.",
        "missing_shares_error": "Could not retrieve shares outstanding from either the primary or fallback data source.",
        "data_source_note": "The app first tries Yahoo Finance and then fills missing fields from Financial Modeling Prep.",
    }
}


def tr(mode: str, key: str):
    if mode == "pl":
        return TEXT["pl"][key]
    if mode == "en":
        return TEXT["en"][key]
    return f"{TEXT['pl'][key]}\n\n{TEXT['en'][key]}"


# =========================
# Data model
# =========================

@dataclass
class CompanyMetrics:
    ticker: str
    company_name: str
    sector: str
    industry: str
    currency: str
    price: float
    market_cap: float
    enterprise_value: float
    shares_outstanding: float
    beta: float
    revenue_ttm: float
    revenue_prev: float
    operating_income_ttm: float
    free_cash_flow_ttm: float
    net_income_ttm: float
    cash: float
    debt: float
    net_debt: float
    op_margin: float
    fcf_margin: float
    revenue_growth: float
    net_cash_to_mcap: float
    trailing_pe: float
    missing_points: int


# =========================
# Data extraction
# =========================

def try_name_to_ticker(user_input: str) -> Tuple[str, str]:
    cleaned = user_input.strip().upper()
    tk = yf.Ticker(cleaned)

    price = get_price_from_ticker(tk)
    if not pd.isna(price):
        try:
            info = tk.info or {}
            return cleaned, info.get("longName", cleaned)
        except Exception:
            return cleaned, cleaned

    return cleaned, cleaned


def get_company_metrics(user_input: str) -> CompanyMetrics:
    ticker, fallback_name = try_name_to_ticker(user_input)
    tk = yf.Ticker(ticker)

    try:
        info = tk.info or {}
    except Exception:
        info = {}

    try:
        financials = tk.financials
    except Exception:
        financials = pd.DataFrame()

    try:
        cashflow = tk.cashflow
    except Exception:
        cashflow = pd.DataFrame()

    try:
        balance = tk.balance_sheet
    except Exception:
        balance = pd.DataFrame()

    # ===== Yahoo first =====
    company_name = info.get("longName") or fallback_name or ticker
    sector = info.get("sector")
    industry = info.get("industry")
    currency = info.get("currency", "USD")

    price = get_price_from_ticker(tk)
    market_cap = safe_float(info.get("marketCap"))
    enterprise_value = safe_float(info.get("enterpriseValue"))
    shares_outstanding = safe_float(info.get("sharesOutstanding"))
    beta = safe_float(info.get("beta"), 1.10)
    trailing_pe = safe_float(info.get("trailingPE"))

    revenue_ttm = np.nan
    revenue_prev = np.nan
    operating_income_ttm = np.nan
    net_income_ttm = np.nan
    free_cash_flow_ttm = np.nan
    cash = np.nan
    debt = np.nan

    if financials is not None and not financials.empty:
        revenue_series = find_series_by_keywords(financials, [
            ["total", "revenue"],
            ["revenue"],
            ["operating", "revenue"],
            ["net", "sales"],
            ["sales"],
        ])

        op_income_series = find_series_by_keywords(financials, [
            ["operating", "income"],
            ["ebit"],
        ])

        net_income_series = find_series_by_keywords(financials, [
            ["net", "income"],
            ["net", "income", "common"],
            ["net", "income", "continuing"],
        ])

        if revenue_series is not None:
            revenue_ttm, revenue_prev = latest_two_values(revenue_series)
        else:
            revenue_ttm = safe_float(info.get("totalRevenue"))

        if op_income_series is not None:
            operating_income_ttm, _ = latest_two_values(op_income_series)

        if net_income_series is not None:
            net_income_ttm, _ = latest_two_values(net_income_series)
        else:
            net_income_ttm = safe_float(info.get("netIncomeToCommon"))
    else:
        revenue_ttm = safe_float(info.get("totalRevenue"))
        net_income_ttm = safe_float(info.get("netIncomeToCommon"))

    if cashflow is not None and not cashflow.empty:
        fcf_series = find_series_by_keywords(cashflow, [
            ["free", "cash", "flow"],
        ])
        ocf_series = find_series_by_keywords(cashflow, [
            ["operating", "cash", "flow"],
            ["cash", "flow", "operating"],
            ["total", "cash", "operating"],
            ["continuing", "operating", "activities"],
        ])
        capex_series = find_series_by_keywords(cashflow, [
            ["capital", "expenditure"],
            ["capital", "expenditures"],
            ["capex"],
        ])

        if fcf_series is not None:
            free_cash_flow_ttm, _ = latest_two_values(fcf_series)
        elif ocf_series is not None and capex_series is not None:
            ocf_latest, _ = latest_two_values(ocf_series)
            capex_latest, _ = latest_two_values(capex_series)
            if not pd.isna(ocf_latest) and not pd.isna(capex_latest):
                free_cash_flow_ttm = ocf_latest - abs(capex_latest)
        else:
            free_cash_flow_ttm = safe_float(info.get("freeCashflow"))
    else:
        free_cash_flow_ttm = safe_float(info.get("freeCashflow"))

    if balance is not None and not balance.empty:
        cash_series = find_series_by_keywords(balance, [
            ["cash", "cash", "equivalents"],
            ["cash", "equivalents"],
            ["cash"],
        ])

        debt_series = find_series_by_keywords(balance, [
            ["total", "debt"],
            ["long", "term", "debt"],
            ["current", "debt"],
        ])

        if cash_series is not None:
            cash, _ = latest_two_values(cash_series)
        else:
            cash = safe_float(info.get("totalCash"))

        if debt_series is not None:
            debt, _ = latest_two_values(debt_series)
        else:
            debt = safe_float(info.get("totalDebt"))
    else:
        cash = safe_float(info.get("totalCash"))
        debt = safe_float(info.get("totalDebt"))

    # ===== Fallback to FMP only if needed =====
    critical_missing = any([
        pd.isna(price) or price <= 0,
        pd.isna(market_cap) or market_cap <= 0,
        pd.isna(shares_outstanding) or shares_outstanding <= 0,
        pd.isna(revenue_ttm) or revenue_ttm <= 0,
        pd.isna(free_cash_flow_ttm),
        pd.isna(cash),
        pd.isna(debt),
    ])

    fmp = {}
    if critical_missing:
        fmp = get_fmp_company_data(ticker)

        company_name = first_nonempty(company_name, fmp.get("company_name"), default=ticker)
        sector = first_nonempty(sector, fmp.get("sector"), default="n/d")
        industry = first_nonempty(industry, fmp.get("industry"), default="n/d")
        currency = first_nonempty(currency, fmp.get("currency"), default="USD")

        price = first_valid(price, fmp.get("price"))
        market_cap = first_valid(market_cap, fmp.get("market_cap"))
        enterprise_value = first_valid(enterprise_value, fmp.get("enterprise_value"))
        shares_outstanding = first_valid(shares_outstanding, fmp.get("shares_outstanding"))
        beta = first_valid(beta, fmp.get("beta"), 1.10)

        revenue_ttm = first_valid(revenue_ttm, fmp.get("revenue_ttm"))
        revenue_prev = first_valid(revenue_prev, fmp.get("revenue_prev"))
        operating_income_ttm = first_valid(operating_income_ttm, fmp.get("operating_income_ttm"))
        free_cash_flow_ttm = first_valid(free_cash_flow_ttm, fmp.get("free_cash_flow_ttm"))
        net_income_ttm = first_valid(net_income_ttm, fmp.get("net_income_ttm"))
        cash = first_valid(cash, fmp.get("cash"))
        debt = first_valid(debt, fmp.get("debt"))

    # ===== Final fallback for shares =====
    if pd.isna(shares_outstanding) or shares_outstanding <= 0:
        if not pd.isna(market_cap) and market_cap > 0 and not pd.isna(price) and price > 0:
            shares_outstanding = market_cap / price

    # ===== Quality / missing points =====
    missing_points = 0
    for x in [price, market_cap, shares_outstanding, revenue_ttm, free_cash_flow_ttm, cash, debt]:
        if pd.isna(x):
            missing_points += 1

    net_debt = debt - cash if not pd.isna(debt) and not pd.isna(cash) else np.nan
    revenue_growth = (
        (revenue_ttm / revenue_prev - 1)
        if (not pd.isna(revenue_ttm) and not pd.isna(revenue_prev) and revenue_prev != 0)
        else np.nan
    )
    op_margin = (
        operating_income_ttm / revenue_ttm
        if (not pd.isna(operating_income_ttm) and not pd.isna(revenue_ttm) and revenue_ttm != 0)
        else np.nan
    )
    fcf_margin = (
        free_cash_flow_ttm / revenue_ttm
        if (not pd.isna(free_cash_flow_ttm) and not pd.isna(revenue_ttm) and revenue_ttm != 0)
        else np.nan
    )
    net_cash_to_mcap = (
        (-net_debt) / market_cap
        if (not pd.isna(net_debt) and not pd.isna(market_cap) and market_cap != 0)
        else np.nan
    )

    return CompanyMetrics(
        ticker=ticker,
        company_name=company_name,
        sector=sector if sector else "n/d",
        industry=industry if industry else "n/d",
        currency=currency if currency else "USD",
        price=price,
        market_cap=market_cap,
        enterprise_value=enterprise_value,
        shares_outstanding=shares_outstanding,
        beta=beta if not pd.isna(beta) else 1.10,
        revenue_ttm=revenue_ttm,
        revenue_prev=revenue_prev,
        operating_income_ttm=operating_income_ttm,
        free_cash_flow_ttm=free_cash_flow_ttm,
        net_income_ttm=net_income_ttm,
        cash=cash,
        debt=debt,
        net_debt=net_debt,
        op_margin=op_margin,
        fcf_margin=fcf_margin,
        revenue_growth=revenue_growth,
        net_cash_to_mcap=net_cash_to_mcap,
        trailing_pe=trailing_pe,
        missing_points=missing_points,
    )


# =========================
# Model defaults
# =========================

def estimate_wacc(beta: float, sector: str) -> float:
    rf = 0.043
    erp = 0.055
    sector_lower = (sector or "").lower()

    sector_premium = 0.0
    if any(k in sector_lower for k in ["technology", "semiconductor", "software", "internet"]):
        sector_premium = 0.0075
    elif any(k in sector_lower for k in ["communication", "consumer cyclical"]):
        sector_premium = 0.005
    elif any(k in sector_lower for k in ["utilities", "consumer defensive", "healthcare"]):
        sector_premium = 0.0
    else:
        sector_premium = 0.003

    coe = rf + (beta if not pd.isna(beta) else 1.10) * erp + sector_premium
    return clamp(coe, 0.08, 0.14)


def estimate_terminal_growth(sector: str) -> float:
    if any(k in (sector or "").lower() for k in ["technology", "semiconductor", "software", "internet"]):
        return 0.03
    return 0.025


def estimate_growth_path(revenue_growth: float, sector: str) -> List[float]:
    start = 0.10 if pd.isna(revenue_growth) else revenue_growth
    start = clamp(start, 0.04, 0.30)
    fade_end = 0.05 if any(k in (sector or "").lower() for k in ["technology", "semiconductor", "software", "internet"]) else 0.04
    return list(np.linspace(start, fade_end, 5))


def estimate_target_fcf_margin(current_fcf_margin: float, current_op_margin: float, sector: str) -> float:
    if pd.isna(current_fcf_margin) and pd.isna(current_op_margin):
        base = 0.12
    else:
        observed = np.nanmean([
            current_fcf_margin,
            current_op_margin * 0.75 if not pd.isna(current_op_margin) else np.nan
        ])
        base = 0.12 if pd.isna(observed) else observed

    sector_lower = (sector or "").lower()
    if any(k in sector_lower for k in ["software", "internet"]):
        target = max(base, 0.18)
    elif any(k in sector_lower for k in ["technology", "semiconductor"]):
        target = max(base, 0.16)
    else:
        target = max(base, 0.10)

    return clamp(target, 0.08, 0.32)


# =========================
# Scenario engine
# =========================

def run_dcf_given_assumptions(metrics: CompanyMetrics, growth_path: List[float], starting_margin: float,
                              target_fcf_margin: float, wacc: float, terminal_growth: float) -> Dict:
    if pd.isna(metrics.revenue_ttm) or metrics.revenue_ttm <= 0:
        raise ValueError("Revenue not available")
    if pd.isna(metrics.shares_outstanding) or metrics.shares_outstanding <= 0:
        raise ValueError("Missing shares")
    if wacc <= terminal_growth:
        raise ValueError("WACC must be higher than terminal growth")

    revenue = metrics.revenue_ttm
    projected_revenues = []
    projected_fcfs = []
    discounted_fcfs = []

    margin_path = np.linspace(starting_margin, target_fcf_margin, 5)

    for year, (g, margin) in enumerate(zip(growth_path, margin_path), start=1):
        revenue = revenue * (1 + g)
        fcf = revenue * margin
        pv = fcf / ((1 + wacc) ** year)
        projected_revenues.append(revenue)
        projected_fcfs.append(fcf)
        discounted_fcfs.append(pv)

    fcf_year_6 = projected_fcfs[-1] * (1 + terminal_growth)
    terminal_value = fcf_year_6 / (wacc - terminal_growth)
    pv_terminal = terminal_value / ((1 + wacc) ** 5)

    enterprise_value = sum(discounted_fcfs) + pv_terminal
    net_debt = 0 if pd.isna(metrics.net_debt) else metrics.net_debt
    equity_value = enterprise_value - net_debt
    fair_value_per_share = equity_value / metrics.shares_outstanding

    return {
        "growth_path": growth_path,
        "starting_margin": starting_margin,
        "target_fcf_margin": target_fcf_margin,
        "wacc": wacc,
        "terminal_growth": terminal_growth,
        "projected_revenues": projected_revenues,
        "projected_fcfs": projected_fcfs,
        "enterprise_value": enterprise_value,
        "equity_value": equity_value,
        "fair_value_per_share": fair_value_per_share,
    }


def build_default_scenarios(metrics: CompanyMetrics):
    base_wacc = estimate_wacc(metrics.beta, metrics.sector)
    base_terminal = estimate_terminal_growth(metrics.sector)
    base_growth_path = estimate_growth_path(metrics.revenue_growth, metrics.sector)
    base_target_margin = estimate_target_fcf_margin(metrics.fcf_margin, metrics.op_margin, metrics.sector)

    starting_margin = metrics.fcf_margin if not pd.isna(metrics.fcf_margin) else base_target_margin * 0.80
    starting_margin = clamp(starting_margin, 0.03, 0.28)

    return {
        "bear": {
            "wacc": min(base_wacc + 0.0125, 0.16),
            "terminal_growth": max(base_terminal - 0.005, 0.02),
            "growth_path": [max(g - 0.04, 0.02) for g in base_growth_path],
            "starting_margin": max(starting_margin - 0.01, 0.03),
            "target_fcf_margin": max(base_target_margin - 0.03, 0.08),
            "weight": 0.25,
        },
        "base": {
            "wacc": base_wacc,
            "terminal_growth": base_terminal,
            "growth_path": base_growth_path,
            "starting_margin": starting_margin,
            "target_fcf_margin": base_target_margin,
            "weight": 0.50,
        },
        "bull": {
            "wacc": max(base_wacc - 0.01, 0.075),
            "terminal_growth": min(base_terminal + 0.005, 0.04),
            "growth_path": [min(g + 0.04, 0.40) for g in base_growth_path],
            "starting_margin": starting_margin,
            "target_fcf_margin": min(base_target_margin + 0.03, 0.35),
            "weight": 0.25,
        },
    }


def multiple_valuation(metrics: CompanyMetrics, manual_pfcf=None) -> Dict:
    if pd.isna(metrics.free_cash_flow_ttm) or metrics.free_cash_flow_ttm <= 0:
        raise ValueError("No positive FCF")

    if manual_pfcf is not None:
        pfcf = manual_pfcf
    else:
        growth = 0 if pd.isna(metrics.revenue_growth) else metrics.revenue_growth
        margin = 0 if pd.isna(metrics.fcf_margin) else metrics.fcf_margin

        if growth >= 0.20 and margin >= 0.18:
            pfcf = 30
        elif growth >= 0.12 and margin >= 0.12:
            pfcf = 24
        elif growth >= 0.06:
            pfcf = 20
        else:
            pfcf = 16

    equity_value = metrics.free_cash_flow_ttm * pfcf
    fair_value_per_share = equity_value / metrics.shares_outstanding

    return {
        "pfcf_multiple": pfcf,
        "equity_value": equity_value,
        "fair_value_per_share": fair_value_per_share,
    }


def fair_value_from_implied_growth(metrics: CompanyMetrics, implied_growth: float, base_scenario: Dict) -> float:
    revenue = metrics.revenue_ttm
    if pd.isna(revenue) or revenue <= 0:
        return np.nan

    projected_fcfs = []
    margin_path = np.linspace(base_scenario["starting_margin"], base_scenario["target_fcf_margin"], 5)

    for year in range(1, 6):
        revenue = revenue * (1 + implied_growth)
        fcf = revenue * margin_path[year - 1]
        projected_fcfs.append(fcf)

    pv_fcfs = [fcf / ((1 + base_scenario["wacc"]) ** year) for year, fcf in enumerate(projected_fcfs, start=1)]
    fcf_year_6 = projected_fcfs[-1] * (1 + base_scenario["terminal_growth"])
    terminal_value = fcf_year_6 / (base_scenario["wacc"] - base_scenario["terminal_growth"])
    pv_terminal = terminal_value / ((1 + base_scenario["wacc"]) ** 5)

    enterprise_value = sum(pv_fcfs) + pv_terminal
    net_debt = 0 if pd.isna(metrics.net_debt) else metrics.net_debt
    equity_value = enterprise_value - net_debt

    return equity_value / metrics.shares_outstanding


def reverse_dcf_implied_growth(metrics: CompanyMetrics, base_scenario: Dict):
    target_price = metrics.price
    low, high = -0.05, 0.50

    def f(g):
        return fair_value_from_implied_growth(metrics, g, base_scenario) - target_price

    try:
        f_low = f(low)
        f_high = f(high)

        if pd.isna(f_low) or pd.isna(f_high) or f_low * f_high > 0:
            return np.nan

        for _ in range(80):
            mid = (low + high) / 2
            f_mid = f(mid)

            if abs(f_mid) < 1e-4:
                return mid

            if f_low * f_mid <= 0:
                high = mid
                f_high = f_mid
            else:
                low = mid
                f_low = f_mid

        return (low + high) / 2
    except Exception:
        return np.nan


# =========================
# Scoring
# =========================

def valuation_label(discount: float, mode: str) -> str:
    labels = TEXT["pl"] if mode == "pl" else TEXT["en"] if mode == "en" else TEXT["pl"]
    if discount >= 0.35:
        return labels["undervalued_strong"]
    if discount >= 0.15:
        return labels["undervalued"]
    if discount > -0.15:
        return labels["neutral"]
    if discount > -0.35:
        return labels["overvalued"]
    return labels["overvalued_strong"]


def confidence_label(missing_points: int) -> str:
    if missing_points <= 1:
        return "A"
    if missing_points <= 3:
        return "B"
    return "C"


def business_quality_score(metrics: CompanyMetrics) -> float:
    score = 0.0

    if not pd.isna(metrics.revenue_growth):
        score += clamp(metrics.revenue_growth, 0, 0.30) / 0.30 * 25
    else:
        score += 8

    if not pd.isna(metrics.op_margin):
        score += clamp(metrics.op_margin, 0, 0.30) / 0.30 * 20
    else:
        score += 6

    if not pd.isna(metrics.fcf_margin):
        score += clamp(metrics.fcf_margin, -0.05, 0.25) / 0.25 * 25
    else:
        score += 6

    if not pd.isna(metrics.net_cash_to_mcap):
        balance_score = clamp(metrics.net_cash_to_mcap, -0.25, 0.20)
        balance_score = (balance_score + 0.25) / 0.45 * 15
        score += balance_score
    else:
        score += 7

    if not pd.isna(metrics.free_cash_flow_ttm):
        score += 15 if metrics.free_cash_flow_ttm > 0 else 4
    else:
        score += 5

    return round(clamp(score, 0, 100), 1)


def quality_label(score: float, mode: str) -> str:
    labels = TEXT["pl"] if mode == "pl" else TEXT["en"] if mode == "en" else TEXT["pl"]
    if score >= 80:
        return labels["high_quality"]
    if score >= 60:
        return labels["good_quality"]
    if score >= 40:
        return labels["medium_quality"]
    return labels["low_quality"]


def simple_decision(label: str, quality_score: float, confidence: str, mode: str):
    txt = TEXT["pl"] if mode == "pl" else TEXT["en"]
    if ("niedowartościowana" in label or "undervalued" in label) and quality_score >= 60 and confidence in ["A", "B"]:
        return txt["should_consider_yes"], txt["buy_expl"]
    if quality_score >= 45:
        return txt["should_consider_maybe"], txt["maybe_expl"]
    return txt["should_consider_no"], txt["no_expl"]


# =========================
# Commentary
# =========================

def build_commentary(metrics: CompanyMetrics, result: Dict, mode: str) -> str:
    fair_value_txt = format_money(result["fair_value"], "$")
    price_txt = format_money(metrics.price, "$")
    upside_txt = format_pct(result["upside"])
    growth_txt = format_pct(metrics.revenue_growth)
    op_margin_txt = format_pct(metrics.op_margin)
    fcf_margin_txt = format_pct(metrics.fcf_margin)
    implied_txt = format_pct(result["reverse_dcf_implied_growth"])

    if mode == "pl":
        decision_title, decision_expl = simple_decision(
            result["label"], result["quality_score"], result["confidence"], "pl"
        )
        lines = [
            f"**Wniosek prostym językiem:** {decision_title}",
            f"{decision_expl}",
            "",
            f"Spółka **{metrics.company_name} ({metrics.ticker})** została oceniona jako **{result['label']}**.",
            f"Nasza wartość godziwa to około **{fair_value_txt}** na akcję, przy cenie rynkowej **{price_txt}**.",
            f"To daje około **{upside_txt}** potencjału względem obecnej ceny.",
            f"Jakość biznesu oceniamy na **{result['quality_score']}/100** ({result['quality_label']}).",
            f"Wiarygodność danych: **{result['confidence']}**.",
            "",
            "Najważniejsze liczby:",
            f"- wzrost przychodów: **{growth_txt}**",
            f"- marża operacyjna: **{op_margin_txt}**",
            f"- marża FCF: **{fcf_margin_txt}**",
            f"- reverse DCF: rynek implikuje około **{implied_txt}** średniorocznego wzrostu FCF przez 5 lat",
            "",
            TEXT["pl"]["impossible_99"],
        ]
        return "\n".join(lines)

    if mode == "en":
        decision_title, decision_expl = simple_decision(
            result["label"], result["quality_score"], result["confidence"], "en"
        )
        lines = [
            f"**Plain-English takeaway:** {decision_title}",
            f"{decision_expl}",
            "",
            f"**{metrics.company_name} ({metrics.ticker})** is rated **{result['label']}**.",
            f"Our fair value estimate is about **{fair_value_txt}** per share versus a market price of **{price_txt}**.",
            f"That implies about **{upside_txt}** upside/downside versus the current price.",
            f"We rate business quality at **{result['quality_score']}/100** ({result['quality_label']}).",
            f"Data confidence: **{result['confidence']}**.",
            "",
            "Key numbers:",
            f"- revenue growth: **{growth_txt}**",
            f"- operating margin: **{op_margin_txt}**",
            f"- FCF margin: **{fcf_margin_txt}**",
            f"- reverse DCF: the market implies about **{implied_txt}** average annual FCF growth for 5 years",
            "",
            TEXT["en"]["impossible_99"],
        ]
        return "\n".join(lines)

    return build_commentary(metrics, result, "pl") + "\n\n" + build_commentary(metrics, result, "en")


# =========================
# Sensitivity
# =========================

def build_sensitivity_table(metrics: CompanyMetrics, base_scenario: Dict):
    wacc_values = [base_scenario["wacc"] - 0.01, base_scenario["wacc"], base_scenario["wacc"] + 0.01]
    tg_values = [
        base_scenario["terminal_growth"] - 0.005,
        base_scenario["terminal_growth"],
        base_scenario["terminal_growth"] + 0.005,
    ]

    wacc_values = [clamp(x, 0.07, 0.18) for x in wacc_values]
    tg_values = [clamp(x, 0.01, 0.05) for x in tg_values]

    data = []
    for tg in tg_values:
        row = {}
        for wacc in wacc_values:
            try:
                sc = run_dcf_given_assumptions(
                    metrics=metrics,
                    growth_path=base_scenario["growth_path"],
                    starting_margin=base_scenario["starting_margin"],
                    target_fcf_margin=base_scenario["target_fcf_margin"],
                    wacc=wacc,
                    terminal_growth=tg
                )
                row[f"WACC {wacc*100:.1f}%"] = round(sc["fair_value_per_share"], 2)
            except Exception:
                row[f"WACC {wacc*100:.1f}%"] = np.nan
        row["Terminal growth"] = f"{tg*100:.1f}%"
        data.append(row)

    df = pd.DataFrame(data)
    cols = ["Terminal growth"] + [c for c in df.columns if c != "Terminal growth"]
    return df[cols]


# =========================
# Final view
# =========================

def build_final_view(metrics: CompanyMetrics, mode: str, manual: Dict) -> Dict:
    default_scenarios = build_default_scenarios(metrics)

    if manual["use_auto"]:
        scenarios_input = default_scenarios
        dcf_weight = 0.70
        multiple_weight = 0.30
        manual_pfcf = None
    else:
        start_growth = manual["start_growth"]
        end_growth = manual["end_growth"]
        base_growth_path = list(np.linspace(start_growth, end_growth, 5))

        scenarios_input = {
            "bear": {
                "wacc": manual["bear_wacc"],
                "terminal_growth": manual["bear_tg"],
                "growth_path": [max(g - manual["bear_growth_delta"], 0.00) for g in base_growth_path],
                "starting_margin": manual["start_margin"],
                "target_fcf_margin": manual["bear_margin"],
                "weight": manual["bear_weight"],
            },
            "base": {
                "wacc": manual["base_wacc"],
                "terminal_growth": manual["base_tg"],
                "growth_path": base_growth_path,
                "starting_margin": manual["start_margin"],
                "target_fcf_margin": manual["base_margin"],
                "weight": manual["base_weight"],
            },
            "bull": {
                "wacc": manual["bull_wacc"],
                "terminal_growth": manual["bull_tg"],
                "growth_path": [g + manual["bull_growth_delta"] for g in base_growth_path],
                "starting_margin": manual["start_margin"],
                "target_fcf_margin": manual["bull_margin"],
                "weight": manual["bull_weight"],
            },
        }
        total_weight = sum(v["weight"] for v in scenarios_input.values())
        for k in scenarios_input:
            scenarios_input[k]["weight"] = scenarios_input[k]["weight"] / total_weight if total_weight > 0 else 1 / 3

        dcf_weight = manual["dcf_weight"]
        multiple_weight = manual["multiple_weight"]
        manual_pfcf = manual["manual_pfcf"]

    scenarios = {}
    for name, params in scenarios_input.items():
        scenarios[name] = run_dcf_given_assumptions(
            metrics=metrics,
            growth_path=params["growth_path"],
            starting_margin=params["starting_margin"],
            target_fcf_margin=params["target_fcf_margin"],
            wacc=params["wacc"],
            terminal_growth=params["terminal_growth"],
        )
        scenarios[name]["weight"] = params["weight"]

    multiple = multiple_valuation(metrics, manual_pfcf=manual_pfcf)

    dcf_weighted = sum(v["fair_value_per_share"] * v["weight"] for v in scenarios.values())
    fair_value = dcf_weight * dcf_weighted + multiple_weight * multiple["fair_value_per_share"]

    discount = (fair_value - metrics.price) / fair_value if fair_value != 0 else np.nan
    upside = (fair_value / metrics.price) - 1 if metrics.price not in [0, np.nan] and not pd.isna(metrics.price) else np.nan
    label = valuation_label(discount, mode)
    quality_score = business_quality_score(metrics)
    quality_text = quality_label(quality_score, mode)
    confidence = confidence_label(metrics.missing_points)
    reverse_growth = reverse_dcf_implied_growth(metrics, scenarios["base"])

    return {
        "scenarios": scenarios,
        "multiple": multiple,
        "dcf_weighted": dcf_weighted,
        "fair_value": fair_value,
        "discount": discount,
        "upside": upside,
        "label": label,
        "quality_score": quality_score,
        "quality_label": quality_text,
        "confidence": confidence,
        "reverse_dcf_implied_growth": reverse_growth,
        "dcf_weight": dcf_weight,
        "multiple_weight": multiple_weight,
    }


# =========================
# UI
# =========================

lang_choice = st.sidebar.selectbox("Language / Język", ["Polski", "English", "PL + EN"], index=2)
mode = "pl" if lang_choice == "Polski" else "en" if lang_choice == "English" else "bi"

st.title(tr(mode, "title"))
st.caption(tr(mode, "caption"))
st.info(tr(mode, "data_source_note"))

query = st.text_input(tr(mode, "input_label"), value="NVDA")

with st.sidebar:
    st.subheader(tr(mode, "sidebar_title"))
    use_auto = st.checkbox(tr(mode, "auto_mode"), value=True)

    st.subheader(tr(mode, "manual_title"))
    base_wacc = st.slider("Base WACC", 0.07, 0.16, 0.10, 0.005, disabled=use_auto)
    bear_wacc = st.slider("Bear WACC", 0.07, 0.18, 0.115, 0.005, disabled=use_auto)
    bull_wacc = st.slider("Bull WACC", 0.06, 0.16, 0.09, 0.005, disabled=use_auto)

    base_tg = st.slider("Base terminal growth", 0.01, 0.05, 0.03, 0.005, disabled=use_auto)
    bear_tg = st.slider("Bear terminal growth", 0.01, 0.05, 0.02, 0.005, disabled=use_auto)
    bull_tg = st.slider("Bull terminal growth", 0.01, 0.05, 0.035, 0.005, disabled=use_auto)

    start_growth = st.slider("Start growth", 0.00, 0.40, 0.15, 0.01, disabled=use_auto)
    end_growth = st.slider("End growth (year 5)", 0.00, 0.15, 0.05, 0.01, disabled=use_auto)
    bear_growth_delta = st.slider("Bear growth delta", 0.00, 0.10, 0.04, 0.01, disabled=use_auto)
    bull_growth_delta = st.slider("Bull growth delta", 0.00, 0.10, 0.04, 0.01, disabled=use_auto)

    start_margin = st.slider("Start FCF margin", 0.00, 0.35, 0.12, 0.01, disabled=use_auto)
    bear_margin = st.slider("Bear target FCF margin", 0.05, 0.35, 0.10, 0.01, disabled=use_auto)
    base_margin = st.slider("Base target FCF margin", 0.05, 0.40, 0.16, 0.01, disabled=use_auto)
    bull_margin = st.slider("Bull target FCF margin", 0.05, 0.45, 0.20, 0.01, disabled=use_auto)

    bear_weight = st.slider("Bear scenario weight", 0.0, 1.0, 0.25, 0.05, disabled=use_auto)
    base_weight = st.slider("Base scenario weight", 0.0, 1.0, 0.50, 0.05, disabled=use_auto)
    bull_weight = st.slider("Bull scenario weight", 0.0, 1.0, 0.25, 0.05, disabled=use_auto)

    dcf_weight = st.slider("DCF weight", 0.0, 1.0, 0.70, 0.05, disabled=use_auto)
    multiple_weight = st.slider("Multiple weight", 0.0, 1.0, 0.30, 0.05, disabled=use_auto)

    manual_pfcf = st.slider("Manual P/FCF multiple", 8, 40, 24, 1, disabled=use_auto)

manual = {
    "use_auto": use_auto,
    "base_wacc": base_wacc,
    "bear_wacc": bear_wacc,
    "bull_wacc": bull_wacc,
    "base_tg": base_tg,
    "bear_tg": bear_tg,
    "bull_tg": bull_tg,
    "start_growth": start_growth,
    "end_growth": end_growth,
    "bear_growth_delta": bear_growth_delta,
    "bull_growth_delta": bull_growth_delta,
    "start_margin": start_margin,
    "bear_margin": bear_margin,
    "base_margin": base_margin,
    "bull_margin": bull_margin,
    "bear_weight": bear_weight,
    "base_weight": base_weight,
    "bull_weight": bull_weight,
    "dcf_weight": dcf_weight,
    "multiple_weight": multiple_weight,
    "manual_pfcf": manual_pfcf,
}

if st.button(tr(mode, "button"), type="primary"):
    try:
        metrics = get_company_metrics(query)
        active_mode = "pl" if mode == "bi" else mode

        if pd.isna(metrics.price) or metrics.price <= 0:
            st.error("Nie udało się pobrać ceny akcji z żadnego źródła / Could not retrieve stock price from any source.")
            st.caption(tr(active_mode, "error_hint"))
            st.stop()

        if pd.isna(metrics.shares_outstanding) or metrics.shares_outstanding <= 0:
            st.error(tr(active_mode, "missing_shares_error"))
            st.caption("Sprawdź, czy w Streamlit Secrets został dodany `FMP_API_KEY`.")
            st.stop()

        if pd.isna(metrics.revenue_ttm) or metrics.revenue_ttm <= 0:
            st.error(tr(active_mode, "revenue_error"))
            st.caption("Sprawdź, czy w Streamlit Secrets został dodany `FMP_API_KEY`.")
            st.stop()

        if pd.isna(metrics.free_cash_flow_ttm) or metrics.free_cash_flow_ttm <= 0:
            st.warning(
                "Brak dodatniego FCF w danych. Wycena końcowa może być ograniczona lub mniej wiarygodna. / "
                "Positive FCF not available. Final valuation may be limited or less reliable."
            )

        result = build_final_view(metrics, active_mode, manual)
        commentary = build_commentary(metrics, result, mode if mode != "bi" else "bi")
        decision_title, decision_expl = simple_decision(
            result["label"], result["quality_score"], result["confidence"], active_mode
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ticker", metrics.ticker)
        c2.metric(tr(mode, "price"), format_money(metrics.price, "$"))
        c3.metric(tr(mode, "fair_value"), format_money(result["fair_value"], "$"))
        c4.metric(tr(mode, "rating"), result["label"])

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Upside / Downside", format_pct(result["upside"]))
        c6.metric(tr(mode, "quality"), f"{result['quality_score']}/100")
        c7.metric(tr(mode, "confidence"), result["confidence"])
        c8.metric("Reverse DCF", format_pct(result["reverse_dcf_implied_growth"]))

        st.subheader(tr(mode, "simple_decision"))
        st.success(f"{decision_title}\n\n{decision_expl}")

        st.subheader(tr(mode, "description"))
        st.markdown(commentary)

        st.subheader(tr(mode, "inputs"))
        inputs_df = pd.DataFrame(
            [
                ["Company / Spółka", metrics.company_name],
                ["Ticker", metrics.ticker],
                ["Sector / Sektor", metrics.sector],
                ["Industry / Branża", metrics.industry],
                ["Currency / Waluta", metrics.currency],
                ["Price / Cena", format_money(metrics.price, "$")],
                ["Market cap", format_money(metrics.market_cap, "$")],
                ["Enterprise value", format_money(metrics.enterprise_value, "$")],
                ["Shares outstanding / Liczba akcji", f"{metrics.shares_outstanding:,.0f}" if not pd.isna(metrics.shares_outstanding) else "n/d"],
                ["Beta", f"{metrics.beta:.2f}" if not pd.isna(metrics.beta) else "n/d"],
                ["Trailing P/E", f"{metrics.trailing_pe:.1f}x" if not pd.isna(metrics.trailing_pe) else "n/d"],
                ["Revenue TTM / Przychody TTM", format_money(metrics.revenue_ttm, "$")],
                ["Operating income TTM", format_money(metrics.operating_income_ttm, "$")],
                ["Net income TTM", format_money(metrics.net_income_ttm, "$")],
                ["FCF TTM", format_money(metrics.free_cash_flow_ttm, "$")],
                ["Cash / Gotówka", format_money(metrics.cash, "$")],
                ["Debt / Dług", format_money(metrics.debt, "$")],
                ["Net debt", format_money(metrics.net_debt, "$")],
                ["Revenue growth / Wzrost przychodów", format_pct(metrics.revenue_growth)],
                ["Operating margin / Marża operacyjna", format_pct(metrics.op_margin)],
                ["FCF margin / Marża FCF", format_pct(metrics.fcf_margin)],
            ],
            columns=["Metric / Metryka", "Value / Wartość"]
        )
        st.dataframe(inputs_df, use_container_width=True, hide_index=True)

        st.subheader(tr(mode, "scenarios"))
        scenario_rows = []
        for name, sc in result["scenarios"].items():
            scenario_rows.append([
                name,
                format_money(sc["fair_value_per_share"], "$"),
                format_pct(sc["wacc"]),
                format_pct(sc["terminal_growth"]),
                format_pct(sc["target_fcf_margin"]),
                format_pct(sc["growth_path"][0]),
                format_pct(sc["growth_path"][-1]),
                f"{sc['weight']*100:.0f}%"
            ])
        scenarios_df = pd.DataFrame(
            scenario_rows,
            columns=[
                "Scenario / Scenariusz",
                "Fair value / share",
                "WACC",
                "Terminal growth",
                "Target FCF margin",
                "Start growth",
                "End growth",
                "Weight / Waga"
            ]
        )
        st.dataframe(scenarios_df, use_container_width=True, hide_index=True)

        st.subheader(tr(mode, "valuation"))
        valuation_df = pd.DataFrame(
            [
                ["DCF weighted fair value / akcję", format_money(result["dcf_weighted"], "$")],
                ["Multiple fair value / akcję", format_money(result["multiple"]["fair_value_per_share"], "$")],
                ["Final fair value / końcowa fair value", format_money(result["fair_value"], "$")],
                ["P/FCF multiple", f"{result['multiple']['pfcf_multiple']}x"],
                ["Discount to fair value", format_pct(result["discount"])],
                ["Upside / Downside", format_pct(result["upside"])],
                ["Rating / Ocena", result["label"]],
            ],
            columns=["Metric / Metryka", "Value / Wartość"]
        )
        st.dataframe(valuation_df, use_container_width=True, hide_index=True)

        st.subheader(tr(mode, "forecast"))
        base = result["scenarios"]["base"]
        base_forecast_df = pd.DataFrame({
            "Year / Rok": [1, 2, 3, 4, 5],
            "Growth / Wzrost": [format_pct(x) for x in base["growth_path"]],
            "Revenue / Przychody": [format_money(x, "$") for x in base["projected_revenues"]],
            "FCF": [format_money(x, "$") for x in base["projected_fcfs"]],
        })
        st.dataframe(base_forecast_df, use_container_width=True, hide_index=True)

        st.subheader(tr(mode, "sensitivity"))
        sensitivity_df = build_sensitivity_table(metrics, base)
        st.dataframe(sensitivity_df, use_container_width=True, hide_index=True)

        st.subheader(tr(mode, "check_next"))
        if mode == "pl":
            for item in TEXT["pl"]["check_items"]:
                st.markdown(f"- {item}")
        elif mode == "en":
            for item in TEXT["en"]["check_items"]:
                st.markdown(f"- {item}")
        else:
            for pl_item, en_item in zip(TEXT["pl"]["check_items"], TEXT["en"]["check_items"]):
                st.markdown(f"- **PL:** {pl_item}")
                st.markdown(f"  **EN:** {en_item}")

        st.info(tr(mode, "warning"))

    except Exception as e:
        st.error(f"Error / Błąd: {e}")
        st.caption(tr(mode, "error_hint"))
