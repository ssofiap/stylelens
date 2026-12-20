import numpy as np
import onnxruntime as ort

from common.preprocess import preprocess


class Embedder:
    """Image -> unit-length embedding. The one embed path shared by the API, indexer and eval."""

    def __init__(self, sess: ort.InferenceSession):
        self.sess = sess
        self.input = sess.get_inputs()[0].name

    @classmethod
    def from_path(cls, onnx_path: str) -> "Embedder":
        return cls(ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"]))

    def embed(self, images):  # list of PIL images -> (n, d), unit length
        x = np.stack([preprocess(i) for i in images]).astype(np.float32)
        e = self.sess.run(None, {self.input: x})[0]
        return e / np.linalg.norm(e, axis=1, keepdims=True)
