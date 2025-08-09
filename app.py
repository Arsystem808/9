
import streamlit as st
from openai import OpenAI
import yfinance as yf
import pandas as pd, numpy as np, os, sys, pathlib, requests, time

st.set_page_config(page_title="CapIntel AI (GPT-5 • Yahoo ONLY V4)", layout="centered")
st.title("CapIntel AI (GPT-5 • Yahoo ONLY V4)")

ROOT = pathlib.Path(__file__).parent

with st.sidebar:
    st.header("Диагностика")
    st.write("Папка:", str(ROOT))
    oa_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    st.write("OpenAI ключ:", "установлен" if oa_key else "нет (будет локальный текст)")
    st.write("Python:", sys.version.split()[0])
    st.caption("Источник данных: **только Yahoo Finance** (`yf.download`). Без CSV, без Alpha, без TradingView.")
    st.markdown("---")
    st.caption("Если видишь ошибку Yahoo — это именно отказ Yahoo. Попробуй другой тикер/период или запусти локально.")

def normalize_ticker(raw: str) -> str:
    RU2EN = str.maketrans({"е":"e","Е":"E","о":"o","О":"O","р":"p","Р":"P","с":"s","С":"S",
                           "а":"a","А":"A","х":"x","Х":"X","у":"y","У":"Y","к":"k","К":"K",
                           "м":"m","М":"M","т":"t","Т":"T","н":"h","Н":"H","в":"b","В":"B",
                           "ь":"","Ь":"","ъ":"","Ъ":"","й":"q","Й":"Q"})
    raw = (raw or "").strip()
    raw = "".join(ch for ch in raw if ch.isalnum() or ch in (".","-","_"))
    raw = raw.translate(RU2EN)
    return raw.upper()

ticker = normalize_ticker(st.text_input("Введите тикер (например, QQQ, AMD, AAPL):"))
horizon = st.selectbox("Горизонт:", ["Авто (ИИ выберет)","Трейд (1-5 дней)", "Среднесрок (1-4 недели)", "Долгосрок (1-6 месяцев)"])
go = st.button("Проанализировать")

@st.cache_data(ttl=300, show_spinner=False)
def load_history_yahoo(ticker: str, horizon: str):
    def normalize(df: pd.DataFrame) -> pd.DataFrame:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        if "Close" not in df.columns and "Adj Close" in df.columns:
            df["Close"] = df["Adj Close"]
        for col in ("Open","High","Low","Close"):
            if col not in df.columns:
                df[col] = np.nan
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df[["Open","High","Low","Close"]].dropna(how="all")

    # Периоды под горизонты
    if horizon == "Трейд (1-5 дней)":
        attempts = [("10d","1h"), ("30d","1d"), ("1mo","1d")]
    elif horizon == "Среднесрок (1-4 недели)":
        attempts = [("1mo","1d"), ("3mo","1d")]
    else:
        attempts = [("6mo","1d"), ("1y","1d"), ("2y","1d")]

    last_err = None
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0 (CapIntelAI)"})
    # короткие таймауты, повторы
    for period, interval in attempts:
        for _ in range(2):
            try:
                df = yf.download(
                    tickers=ticker,
                    period=period,
                    interval=interval,
                    auto_adjust=False,
                    actions=False,
                    progress=False,
                    threads=False,
                    session=sess,
                )
                if isinstance(df, pd.DataFrame) and not df.empty:
                    return normalize(df), f"Yahoo (download {interval} {period})"
            except Exception as e:
                last_err = e
                time.sleep(0.8)

    if last_err:
        raise RuntimeError(f"Yahoo не вернул данные: {type(last_err).__name__}: {last_err}")
    raise RuntimeError("Yahoo не вернул данные (пусто без исключения)")

def prev_period_hlc(df: pd.DataFrame, scale: str):
    if scale == "day":
        prev = df.iloc[-2]
    elif scale == "week":
        prev = df.resample("W").agg({"High":"max","Low":"min","Close":"last"}).dropna().iloc[-2]
    elif scale == "month":
        prev = df.resample("M").agg({"High":"max","Low":"min","Close":"last"}).dropna().iloc[-2]
    elif scale == "year":
        prev = df.resample("Y").agg({"High":"max","Low":"min","Close":"last"}).dropna().iloc[-2]
    else:
        prev = df.iloc[-2]
    return float(prev["High"]), float(prev["Low"]), float(prev["Close"])

def fib_pivots_from_prev(H, L, C):
    P = (H + L + C) / 3.0
    R = (H - L)
    R1 = P + 0.382 * R
    R2 = P + 0.618 * R
    R3 = P + 1.000 * R
    S1 = P - 0.382 * R
    S2 = P - 0.618 * R
    S3 = P - 1.000 * R
    return P, R1, R2, R3, S1, S2, S3

def atr(df: pd.DataFrame, period: int = 14) -> float:
    hi = df["High"]; lo = df["Low"]; cl = df["Close"]
    tr = pd.concat([(hi - lo), (hi - cl.shift()).abs(), (lo - cl.shift()).abs()], axis=1).max(axis=1)
    v = tr.rolling(period).mean().dropna()
    return float(v.iloc[-1]) if len(v)>0 else float(tr.mean())

def heikin_ashi_close(df: pd.DataFrame) -> pd.Series:
    return (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0

def macd_hist(close: pd.Series) -> pd.Series:
    exp1 = close.ewm(span=12, adjust=False).mean()
    exp2 = close.ewm(span=26, adjust=False).mean()
    macd_line = exp1 - exp2
    signal = macd_line.ewm(span=9, adjust=False).mean()
    return macd_line - signal

def sign_streak(series: pd.Series):
    s = np.sign(series.dropna())
    if len(s)==0: return 0
    last = s.iloc[-1]; k=0
    for v in reversed(s.values):
        if v==last and v!=0: k+=1
        else: break
    return int(k*(1 if last>0 else -1))

def pick_targets(direction, piv, horizon, price_now):
    hz = horizon if horizon!="Авто (ИИ выберет)" else "Среднесрок (1-4 недели)"
    P,R1,R2,R3,S1,S2,S3 = piv
    width = abs((R1 - P)) + abs((P - S1))
    if width == 0: width = abs(R3 - S3) if (R3 and S3) else max(1.0, P*0.05)
    width /= 2.0
    ext_up1 = P + 1.272*width; ext_up2 = P + 1.618*width
    ext_dn1 = P - 1.272*width; ext_dn2 = P - 1.618*width
    need = {"Трейд (1-5 дней)":0.012, "Среднесрок (1-4 недели)":0.06, "Долгосрок (1-6 месяцев)":0.12}[hz]
    if direction=="LONG":
        cands = sorted({x for x in [R1,R2,R3,ext_up1,ext_up2] if x and x>price_now})
    else:
        cands = sorted({x for x in [S1,S2,S3,ext_dn1,ext_dn2] if x and x<price_now}, reverse=True)
    use = [x for x in cands if abs(x-price_now)/max(price_now,1e-6) >= need] or cands
    if not use: return None, None
    return (use[0], use[1] if len(use)>1 else use[0])

def make_plan(price_now, horizon, piv, df):
    hz = horizon if horizon!="Авто (ИИ выберет)" else "Среднесрок (1-4 недели)"
    P,R1,R2,R3,S1,S2,S3 = piv
    ha_len = sign_streak(heikin_ashi_close(df).diff())
    macd_len = sign_streak(macd_hist(df["Close"]))
    overext = (hz!="Трейд (1-5 дней)" and ha_len>=4 and macd_len>=4 and price_now>=R1)
    atr_k = {"Трейд (1-5 дней)":1.0, "Среднесрок (1-4 недели)":1.7, "Долгосрок (1-6 месяцев)":2.3}[hz]
    curr_atr = atr(df)

    if overext or price_now>=R2:
        base="SHORT"; entry=max(R2, price_now); tp1,tp2=pick_targets("SHORT",piv,horizon,price_now); sl=entry+atr_k*curr_atr
        alt="LONG"; alt_entry=min(P,price_now); alt_t1,alt_t2=pick_targets("LONG",piv,horizon,price_now); alt_sl=alt_entry-atr_k*curr_atr
    elif price_now<=S2:
        base="LONG"; entry=min(P, price_now); tp1,tp2=pick_targets("LONG",piv,horizon,price_now); sl=entry-atr_k*curr_atr
        alt="SHORT"; alt_entry=max(R2,price_now); alt_t1,alt_t2=pick_targets("SHORT",piv,horizon,price_now); alt_sl=alt_entry+atr_k*curr_atr
    else:
        base="WAIT"; entry=tp1=tp2=sl=None
        alt="LONG"; alt_entry=min(P,price_now); alt_t1,alt_t2=pick_targets("LONG",piv,horizon,price_now); alt_sl=alt_entry-atr_k*curr_atr

    def r2(x):
        try: return None if x is None else round(float(x),2)
        except: return None
    return {k:(r2(v) if isinstance(v,(int,float)) else v) for k,v in {
        "base_action":base, "entry":entry, "tp1":tp1, "tp2":tp2, "sl":sl,
        "alt_action":alt, "alt_entry":alt_entry, "alt_tp1":alt_t1, "alt_tp2":alt_t2, "alt_sl":alt_sl
    }.items()}

def auto_horizon(df):
    if len(df) < 60: return "Среднесрок (1-4 недели)", "данных мало"
    year = df.tail(252)
    rng = year["Close"].max() - year["Close"].min()
    pos = (df["Close"].iloc[-1] - year["Close"].min()) / max(rng,1e-6)
    vol = (df["Close"].pct_change().tail(20).std())
    if pos>0.9 or pos<0.1:
        return "Долгосрок (1-6 месяцев)", "близко к краю годового диапазона"
    if vol>0.02:
        return "Трейд (1-5 дней)", "волатильность повышена"
    return "Среднесрок (1-4 недели)", "умеренная волатильность"

if go and ticker:
    try:
        _hz = horizon
        if horizon == "Авто (ИИ выберет)":
            df_pre, _ = load_history_yahoo(ticker, "Среднесрок (1-4 недели)")
            _hz, reason = auto_horizon(df_pre)
            st.info(f"Автовыбор горизонта: **{_hz}** ({reason})")
            df, src = load_history_yahoo(ticker, _hz)
        else:
            df, src = load_history_yahoo(ticker, horizon)
            _hz = horizon
        if df is None or df.empty:
            st.error("Yahoo не вернул данные по тикеру."); st.stop()
        st.caption(f"Источник: {src} | строк: {len(df)} | период: {df.index.min().date()} → {df.index.max().date()}")
    except Exception as e:
        st.error(f"Ошибка загрузки с Yahoo: {e}"); st.stop()

    price = float(df['Close'].iloc[-1])
    scale = "week" if _hz=="Трейд (1-5 дней)" else ("month" if _hz=="Среднесрок (1-4 недели)" else "year")
    try:
        H,L,C = prev_period_hlc(df, scale)
    except Exception:
        H,L,C = float(df["High"].iloc[-20:].max()), float(df["Low"].iloc[-20:].min()), float(df["Close"].iloc[-2])
    piv = fib_pivots_from_prev(H,L,C)
    plan = make_plan(price, _hz, piv, df)

    def v(x): return "" if x in (None,"None") else str(x)
    main_label = "WAIT" if plan["base_action"]=="WAIT" else ("Лонг" if plan["base_action"]=="LONG" else "Шорт")
    alt_label  = "лонг" if plan["alt_action"]=="LONG" else "шорт"

    user_text = f"""
Результат анализа: {ticker} — {_hz}

Видится мне, что рынок слегка вымотан последним движением — ходы становятся короче.

Рекомендация: {main_label}
{"→ Вход сейчас не даёт преимущества — ждём область возобновления спроса." if plan['base_action']=="WAIT" else ""}
{"→ Лонг: набор от " + v(plan['entry']) + ", ориентиры " + v(plan['tp1']) + " / " + v(plan['tp2']) + ", защита " + v(plan['sl']) + "." if plan['base_action']=="LONG" else ""}
{"→ Шорт: работа от " + v(plan['entry']) + ", цели " + v(plan['tp1']) + " / " + v(plan['tp2']) + ", защита выше " + v(plan['sl']) + "." if plan['base_action']=="SHORT" else ""}

Альтернатива: {alt_label}
→ вход около {v(plan['alt_entry'])}, цели {v(plan['alt_tp1'])} / {v(plan['alt_tp2'])}, защита {v(plan['alt_sl'])}.
"""

    oa_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    text = None; err = None
    if oa_key:
        try:
            client = OpenAI(api_key=oa_key)
            resp = client.chat.completions.create(
                model="gpt-5",
                messages=[
                    {"role":"system","content":"Пиши как опытный трейдер Арсен; без раскрытия методик, только цены и действия. Никаких слов про индикаторы."},
                    {"role":"user","content":user_text}
                ],
                max_completion_tokens=700
            )
            text = (resp.choices[0].message.content or "").strip()
        except Exception as e:
            err = f"GPT ошибка: {e}"
    if not text:
        text = user_text + ("" if not err else f"\n\n({err})")

    st.markdown(f"### {ticker} — текущая цена: ${round(price,2)}")
    st.markdown("### Результат:")
    st.write(text)

    with st.expander("Диагностика шага ответа"):
        st.write({"plan": plan, "horizon_used": _hz})
        st.write({"rows": len(df), "period": f"{df.index.min().date()} → {df.index.max().date()}"})

