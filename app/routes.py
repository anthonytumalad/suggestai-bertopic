from fastapi import APIRouter
from app.schemas import TopicRequest, TopicResponse
from app.topic_model import TopicModel

router = APIRouter()
topic_model_instance = TopicModel()

@router.post("/topics", response_model=TopicResponse)
def generate_topics(request: TopicRequest):
    return topic_model_instance.fit_transform(request.documents)