# The index is built beforehand (python main.py ingest) and copied in.
# GEMINI_API_KEY is supplied when the container runs, never stored in the image.
FROM python:3.11-slim
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=app rag ./rag
RUN mkdir -p data/models && python -c "from rag.embed import embed_question; embed_question('warm')" && chown -R app data
COPY --chown=app app.py ./
COPY --chown=app web ./web
COPY --chown=app data/documents.json ./data/
COPY --chown=app data/index/filings ./data/index/filings
USER app
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
