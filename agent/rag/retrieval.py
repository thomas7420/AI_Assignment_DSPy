import re
from pathlib import Path
from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class DocumentChunk:
    
    def __init__(self, chunk_id: str, content: str, source: str):
        self.chunk_id = chunk_id
        self.content = content
        self.source = source
    
    def __repr__(self):
        return f"DocumentChunk(id={self.chunk_id}, source={self.source})"


class SimpleRetriever:
    
    def __init__(self, docs_dir: str = "docs"):
        self.docs_dir = Path(docs_dir)
        self.chunks: List[DocumentChunk] = []
        self.vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=500,
            ngram_range=(1, 2)
        )
        self.tfidf_matrix = None
        self._load_documents()
    
    def _chunk_document(self, content: str, source: str) -> List[DocumentChunk]:
        chunks = []
        

        sections = re.split(r'\n\n+|(?=^#+\s)', content, flags=re.MULTILINE)
        
        chunk_idx = 0
        for section in sections:
            section = section.strip()
            if len(section) < 20: 
                continue
            
            chunk_id = f"{source}::chunk{chunk_idx}"
            chunks.append(DocumentChunk(chunk_id, section, source))
            chunk_idx += 1
        
        return chunks
    
    def _load_documents(self):
        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Documents directory not found: {self.docs_dir}")
        
        for md_file in self.docs_dir.glob("*.md"):
            with open(md_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            source = md_file.stem  
            chunks = self._chunk_document(content, source)
            self.chunks.extend(chunks)
        
        if not self.chunks:
            raise ValueError("No document chunks loaded")
        
        chunk_texts = [chunk.content for chunk in self.chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(chunk_texts)
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[DocumentChunk, float]]:
        query_vec = self.vectorizer.transform([query])
        
        similarities = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:  
                results.append((self.chunks[idx], float(similarities[idx])))
        
        return results
    
    def get_chunk_by_id(self, chunk_id: str) -> DocumentChunk:
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None