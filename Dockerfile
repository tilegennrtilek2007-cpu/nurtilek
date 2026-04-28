# Python-ның жеңіл нұсқасын қолданамыз
FROM python:3.9-slim

# Жүйелік кітапханаларды орнату (OpenCV үшін қажет)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Жұмыс папкасын құру
WORKDIR /app

# Файлдарды көшіру
COPY . .

# Python кітапханаларын орнату
RUN pip install --no-cache-dir -r requirements.txt

# Flask портын ашу
EXPOSE 7860

# Gunicorn арқылы қолданбаны іске қосу
# Hugging Face 7860 портын талап етеді
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "app:app"]