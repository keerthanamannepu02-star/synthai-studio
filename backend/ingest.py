import os
from typing import List
import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel
from pypdf import PdfReader
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class DocumentChunk(BaseModel):
    chunk_id: str
    source_name: str
    page_number: int
    chunk_index: int
    text: str


def clean_extracted_text(text: str) -> str:
    # Fix Rupee symbol glitch (` -> ₹) and normalize extra spaces
    text = text.replace("`", "₹")
    return " ".join(text.split())


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    text = clean_extracted_text(text)
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        if end < text_length:
            last_period = text.rfind(".", start, end)
            last_space = text.rfind(" ", start, end)
            if last_period > start + (chunk_size // 2):
                end = last_period + 1
            elif last_space > start + (chunk_size // 2):
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap if end < text_length else text_length

    return chunks


def process_pdf(file_path: str) -> List[DocumentChunk]:
    reader = PdfReader(file_path)
    source_name = os.path.basename(file_path)
    all_chunks: List[DocumentChunk] = []
    chunk_counter = 0

    for page_idx, page in enumerate(reader.pages):
        raw_text = page.extract_text() or ""
        for text_piece in chunk_text(raw_text):
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"{source_name}_p{page_idx + 1}_c{chunk_counter}",
                    source_name=source_name,
                    page_number=page_idx + 1,
                    chunk_index=chunk_counter,
                    text=text_piece,
                )
            )
            chunk_counter += 1

    return all_chunks


def process_raw_text(source_name: str, text: str) -> List[DocumentChunk]:
    all_chunks: List[DocumentChunk] = []
    for idx, text_piece in enumerate(chunk_text(text)):
        all_chunks.append(
            DocumentChunk(
                chunk_id=f"{source_name}_p1_c{idx}",
                source_name=source_name,
                page_number=1,
                chunk_index=idx,
                text=text_piece,
            )
        )
    return all_chunks


def process_url(url: str) -> tuple[str, List[DocumentChunk]]:
    headers = {"User-Agent": "Mozilla/5.0"}
    res = requests.get(url, headers=headers, timeout=15, verify=False)
    res.raise_for_status()

    soup = BeautifulSoup(res.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else url
    clean_title = title[:60]
    body_text = soup.get_text(separator=" ")

    chunks = process_raw_text(clean_title, body_text)
    return clean_title, chunks