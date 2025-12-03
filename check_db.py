"""Quick script to check ChromaDB contents."""
import sys
sys.path.insert(0, 'D:/Ai_support_agent')

from src.rag.vector_store import vector_store

# Get count
count = vector_store.get_collection_count()
print(f'Total documents in vector store: {count}')

# Get all documents
results = vector_store.vectorstore.get()

print(f'\nDocument sources:')
sources = set()
for metadata in results['metadatas']:
    source = metadata.get('source', 'Unknown')
    sources.add(source)

for i, source in enumerate(sources, 1):
    print(f'{i}. {source}')

print(f'\nTotal unique sources: {len(sources)}')
