from sentence_transformers import SentenceTransformer
from pymilvus import connections, FieldSchema, CollectionSchema, DataType
import pandas as pd
from pymilvus import utility

# ---------------- Step 1: Load data ----------------
with open("data.txt", "r") as f:
    texts = [line.strip() for line in f if line.strip()]

print(f"Loaded {len(texts)} sentences.")

# ---------------- Step 2: Create embeddings ----------------
model = SentenceTransformer("all-MiniLM-L6-v2")  # small & fast
embeddings = model.encode(texts, normalize_embeddings=True)

print(f"Embeddings shape: {embeddings.shape}")

# ---------------- Step 3: Connect to Milvus ----------------
connections.connect("default", host="127.0.0.1", port="19530")

# Define schema (Milvus collection)
text_field = FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=1024)
vec_field = FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=embeddings.shape[1])
id_field  = FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True)

schema = CollectionSchema(
    fields=[id_field, text_field, vec_field],
    description="Simple semantic search demo"
)

# Create or load collection
collection_name = "semantic_demo"
# if collection_name in [c.name for c in utility.list_collections()]:
#     collection = utility(collection_name)
# else:
#     collection = utility(collection_name, schema)
# Create or load collection
from pymilvus import Collection

if collection_name in utility.list_collections():
    collection = Collection(collection_name)
else:
    collection = Collection(name=collection_name, schema=schema)

# ---------------- Step 4: Insert data ----------------
insert_data = [
    [t for t in texts],                # text
    [e.tolist() for e in embeddings]   # embedding vectors
]

# Note: must follow schema order (excluding auto_id field)
collection.insert([insert_data[0], insert_data[1]])

print(f"Inserted {len(texts)} records into Milvus collection '{collection_name}'.")

# ---------------- Step 4b: Create index ----------------
index_params = {
    "index_type": "IVF_FLAT",   # or "HNSW" / "IVF_SQ8" / "AUTOINDEX"
    "metric_type": "IP",        # or "L2" depending on your use case
    "params": {"nlist": 128}
}

collection.create_index(
    field_name="embedding",
    index_params=index_params
)

print("✅ Index created successfully.")
collection.load()

# ---------------- Step 5: Search ----------------
query = "What is a vector database?"
query_vec = model.encode([query], normalize_embeddings=True)

results = collection.search(
    data=query_vec,
    anns_field="embedding",
    param={"metric_type": "IP", "params": {"nprobe": 10}},
    limit=3,
    output_fields=["text"]
)

print("\n🔍 Query:", query)
for hit in results[0]:
    print(f"- {hit.entity.get('text')} (score={hit.distance:.4f})")

# ---------------- Optional: Cleanup ----------------
# collection.drop()  # uncomment to delete after testing
