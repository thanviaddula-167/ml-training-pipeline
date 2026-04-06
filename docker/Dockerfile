FROM python:3.11-slim 
WORKDIR /opt/ml/code 
COPY src/requirements.txt . 
RUN pip install -r requirements.txt 
COPY src/ . 
ENTRYPOINT ["python", "train.py"]
