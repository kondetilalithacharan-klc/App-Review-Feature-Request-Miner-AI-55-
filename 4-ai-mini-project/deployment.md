# Deployment Guide — App Review Feature-Request Miner (`AI-55`)

## Option A: Run Locally (Windows / macOS / Linux)
1. Navigate to the mini-project directory:
   ```bash
   cd 4-ai-mini-project
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Set your Groq API key in environment variables or `.env`:
   ```powershell
   $env:GROQ_API_KEY="gsk_your_key_here"
   ```
4. Launch the Streamlit app:
   ```bash
   python -m streamlit run app.py
   ```
5. Open `http://localhost:8501` in your browser.

## Option B: Deploy Free on Streamlit Community Cloud
1. Push `my-ai-portfolio/` to your GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **New app** and configure:
   - **Repository:** `<your-github-username>/my-ai-portfolio`
   - **Branch:** `main`
   - **Main file path:** `4-ai-mini-project/app.py`
4. Under **Advanced settings -> Secrets**, add:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
5. Click **Deploy**. Streamlit automatically installs `4-ai-mini-project/requirements.txt` and serves the live URL.
