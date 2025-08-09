
# CapIntel AI (GPT-5 • Yahoo ONLY V4)

- Источник котировок: **только Yahoo Finance** через `yf.download` (с сессией, заголовком и ретраями).
- Без Alpha, CSV, TradingView.
- Авто-горизонт и «человеческий» текст без раскрытия методик.
- Фибо-пивоты (S1–S3/R1–R3), ATR, скрытая логика.

## Запуск
1) `pip install -r requirements.txt`
2) `.streamlit/secrets.toml`:
```
OPENAI_API_KEY="sk-..."
```
3) `streamlit run app.py`
