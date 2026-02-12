import numpy as np

with open("documents.txt", "r", encoding="utf-8") as f:
    docs = f.readlines()

embedding_dim = 512
num_documents = len(docs)

embeddings = np.random.rand(num_documents, embedding_dim).astype(np.float32)
np.save("embeddings.npy", embeddings)

print("✅ embeddings.npy created with shape:", embeddings.shape)
