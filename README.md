# AI Data Analyst Dashboard

Upload any CSV → auto-cleans data → auto-generates charts → gives AI business insights (powered by Groq).

## Files
- `app.py` — main Streamlit app (entry point)
- `requirements.txt` — dependencies for Streamlit Cloud

## Deploy on Streamlit Cloud

1. Create a new GitHub repo and upload `app.py` and `requirements.txt` to it (root of the repo, not inside a folder).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click "New app" → select your repo → set main file path to `app.py` → Deploy.
4. Once deployed, open the live link.
5. In the app's sidebar, paste your Groq API key (get one free at https://console.groq.com) and upload a CSV.

## Run locally instead (optional)

```
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- The API key is entered by the user in the sidebar at runtime — it is never stored in the code, so it's safe to make the GitHub repo public.
- Works with any CSV: it auto-detects numeric, categorical, and date columns.
try it 

https://sales-analyzer-summary0.streamlit.app/
