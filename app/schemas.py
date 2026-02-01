from pydantic import BaseModel
from typing import List, Dict

class TopicRequest(BaseModel):
    documents: List[str] 

class TopicResponse(BaseModel):
    topics: List[int]
    summary: List[Dict]

