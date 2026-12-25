from pathlib import Path
import yaml
from pydantic import BaseModel

from src.router.embeddings import cosine_similarity, get_embedding

ANCHORS_PATH = Path("config/route_anchors.yaml")
CLOUD_MARGIN_THRESHOLD = 0.02       #higher = stricter; lower = routes to cloud sooner

class ClassificationResult(BaseModel):
    tier: str                   #"local" or "cloud"
    local_score: float
    cloud_score: float
    margin: float               #cloud_score - local_score
    reason: str

def _average_vectors(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        raise ValueError("Anchor list cannot be empty")
    return [sum(values)/len(vectors) for values in zip(*vectors)]

class CentroidRouter:
    def __init__(
        self,
        anchors_path: Path = ANCHORS_PATH,
        margin_threshold: float = CLOUD_MARGIN_THRESHOLD,
    ):

        self.anchors_path = anchors_path
        self.margin_threshold = margin_threshold
        self.local_centroid: list[float] | None = None
        self.cloud_centroid: list[float] | None = None

    async def initialize(self) -> None:
        #load the yaml anchors and compute centroids of vectors once
        data = yaml.safe_load(self.anchors_path.read_text(encoding="utf-8"))
        local_anchor_embeddings = []
        for prompt in data["local"]:
            embedding = await get_embedding(prompt)
            local_anchor_embeddings.append(embedding)
        
        self.local_centroid = _average_vectors(local_anchor_embeddings)

        cloud_anchor_embeddings = []
        for prompt in data["cloud"]:
            embedding = await get_embedding(prompt)
            cloud_anchor_embeddings.append(embedding)
        
        self.cloud_centroid = _average_vectors(cloud_anchor_embeddings)

    def classify(self, prompt_embedding: list[float]) -> ClassificationResult:
        if self.cloud_centroid is None or self.local_centroid is None:
            raise RuntimeError("CentroidRouter is not initialized.")
        
        local_score = cosine_similarity(prompt_embedding, self.local_centroid)
        cloud_score = cosine_similarity(prompt_embedding, self.cloud_centroid)
        margin = round(cloud_score - local_score, 4)

        if margin >= self.margin_threshold:
            tier = "cloud"
            reason = f"centroid_cloud(margin={margin:+.4f})"
        else:
            tier = "local"
            reason = f"centroid_local(margin={margin:+.4f})"
        
        return ClassificationResult(
            tier=tier,
            local_score=round(local_score, 4),
            cloud_score=round(cloud_score, 4),
            margin=margin,
            reason=reason,
)

centroid_router = CentroidRouter()
            

        