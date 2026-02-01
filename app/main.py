from fastapi import FastAPI
from app.routes import router as topic_router

app = FastAPI(title="BERTopic Microservice")

app.include_router(topic_router)
