# Deploying RemoteHunt AI to GitHub & Streamlit Community Cloud

## 1. Security Check (Before Pushing)
- `.gitignore` excludes `.env` and `.streamlit/secrets.toml` so your API keys are never uploaded to GitHub.
- `.streamlit/secrets.toml.example` is tracked as a safe template.

## 2. Push to GitHub
If not already pushed:
```bash
git init
git add .
git commit -m "Add RemoteHunt AI multi-agent Streamlit app"
gh repo create remotehunt-ai --public --source=. --remote=origin --push
```

## 3. Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with your GitHub account.
2. Click **Create app** (or **New app**) -> **Deploy a public app from GitHub**.
3. Select your repository, branch (`main`), and set **Main file path** to `streamlit_app.py`.
4. Click **Advanced settings...** -> **Secrets** and paste the contents of your local `.streamlit/secrets.toml`:
   ```toml
   GROQ_API_KEY = "gsk_..."
   DEEPSEEK_API_KEY = ""
   ```
5. Click **Deploy!** Streamlit Cloud will install packages from `requirements.txt` and launch `streamlit_app.py`.
