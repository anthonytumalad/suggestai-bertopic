from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
import ollama
from typing import List, Dict, Any

class TopicModel:
    def __init__(self, ollama_model: str = "llama3.2:latest"):
        self.embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.ollama_model = ollama_model
        self.topic_model = BERTopic(
            embedding_model=self.embedding_model, 
            language="multilingual"
        )
        self.custom_labels_dict = {}
    
    def fit_transform(self, documents: List[str]) -> Dict[str, Any]:
        topics, _ = self.topic_model.fit_transform(documents)
        
        self._improve_labels()
        
        topic_info = self.topic_model.get_topic_info()
        
        summary = []
        for _, row in topic_info.iterrows():
            topic_id = int(row["Topic"])
            summary.append({
                "topic": topic_id,
                "count": int(row["Count"]),
                "name": str(row["Name"]),
                "label": self.custom_labels_dict.get(topic_id, str(row["Name"]))
            })
        
        return {"topics": topics, "summary": summary}
    
    def _improve_labels(self) -> None:
        all_topics = self.topic_model.get_topics()
        
        for topic_id in all_topics.keys():
            if topic_id == -1:
                self.custom_labels_dict[topic_id] = "Outliers"
                continue
            
            topic_words = self.topic_model.get_topic(topic_id)
            if not topic_words:
                continue
                
            keywords = [word for word, score in topic_words[:7]]
            keywords_str = ", ".join(keywords)
            
            prompt = f"""These keywords describe a topic (may contain Tagalog, Bicol, or English): Keywords: {keywords_str}
            
            Create a SHORT topic label (2-4 words). Use the SAME language as the keywords. If mixed languages, use English.
            
            Topic label:"""
            
            try:
                print(f"Generating label for topic {topic_id} with keywords: {keywords_str}")
                
                response = ollama.generate(
                    model=self.ollama_model,
                    prompt=prompt,
                    options={
                        "temperature": 0.2,
                        "num_predict": 15
                    }
                )
                
                label = response['response'].strip()
                
                label = label.replace('"', '').replace("'", "")
                label = label.replace("Topic:", "").replace("Label:", "")
                label = label.replace("I couldn't", "").replace("I couldnt", "")
                label = label.strip()
                
                label = label.split('\n')[0]
                
                if len(label) > 50 or label.lower().startswith(("the topic", "this topic", "i don't", "i cant")):
                    label = " ".join(keywords[:3]).title()
                
                self.custom_labels_dict[topic_id] = label
                print(f"  → Generated label: {label}")
                
            except Exception as e:
                print(f"  → Error: {e}, using fallback")
                self.custom_labels_dict[topic_id] = " ".join(keywords[:3]).title()
        
        print(f"\nGenerated {len(self.custom_labels_dict)} custom labels!")