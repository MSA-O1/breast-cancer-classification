FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=user:user src ./src
COPY --chown=user:user scripts ./scripts
COPY --chown=user:user app ./app
RUN chown user:user /app
USER user
ENV HOME=/home/user
RUN python scripts/train.py
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
